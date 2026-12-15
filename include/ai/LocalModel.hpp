#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <atomic>
#include <bit>
#include <optional>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "BPE.hpp"
#include "Kernels.hpp"
#include "Safetensors.hpp"
#include "gpu/Device.hpp"
#include "Tensor.hpp"
#include "../files/JSON.hpp"
#include "../math/Random.hpp"

/*
    One loader and one forward pass for any dense decoder-only transformer.

    Every such model is the same residual stream - each block reads the bus,
    computes, and adds back - and they differ only in which pieces are dropped
    into four slots: how it normalises, how it encodes position, what its feed
    forward looks like, and how its weights happen to be laid out on disk.
    Those differences are DATA, held in an ArchSpec, not code.

    The trick that keeps the hot loop clean is that most of the variation is
    absorbed at load time and then never mentioned again:

        Conv1D [in,out] vs Linear [out,in]  transposed once at load
        fused qkv_proj vs split q/k/v       sliced into views, no copy
        fused gate_up_proj vs split         same
        tensor naming                       a table of format strings
        head_dim stated vs derived          resolved into the config
        tied vs separate lm_head            resolved to one pointer
        missing q_norm/k_norm               a null tensor that is skipped

    What is left is four enum branches evaluated once per layer, against
    matmuls that take milliseconds. They cost nothing.

    Covered: gpt2, llama, mistral, qwen2, qwen3, phi3, and anything else that
    is a dense decoder with the same parts. Beyond those, the newer machines
    that are not just different settings each get their own mixer or block:
    Gated DeltaNet and mixture-of-experts for qwen3_5 / qwen3_next / qwen3_moe,
    and for glm5_next (GLM-5.3-Flash) Kimi Delta Attention, multi-head latent
    attention with a sparse indexer, and hyper-connections that widen the
    residual stream into several. qwen4_moe (Qwen4-35B-A3B) adds its own
    low-rank kind of those, a per-layer hashed n-gram embedding whose table
    stays on disk, and an indexer in front of ordinary attention.

    NOT covered: state-space blocks. A multimodal checkpoint loads here as
    its text model, with the vision weights read past; Vision.hpp reads the
    Qwen3.5 / Qwen4 vision tower on its own and feeds images in through
    LocalSplice, with the M-RoPE positions this model already rotates by.
*/

namespace ai {

/* ========================================================================= //
    The axes of variation
// ========================================================================= */

/*
    Which mixer a layer uses. Everything before Qwen3.5 used softmax attention
    in every layer; the qwen3_5 family alternates, with three linear-attention
    layers for every full-attention one. The choice is per LAYER, not per
    model, so it lives in the config rather than the spec.

    GLM-5.3 alternates too, between two mixers neither of the others has:
    KimiDelta is the delta rule again with the decay per CHANNEL rather than
    per head, and LatentAttention is softmax attention whose keys and values
    are both decompressed from one small shared latent per token.
*/
enum class MixerKind    { Attention, GatedDeltaNet, KimiDelta, LatentAttention };

enum class NormKind     { LayerNorm, RMSNorm };
enum class PosKind      { Learned, RoPE };
/*
    MoE: the feed forward is a bank of small SwiGLU experts of which only a
    handful run per token, chosen by a router, plus one shared expert that
    always runs. The parameter count is enormous and the work per token is
    not, which is the whole trade: Qwen3-Next carries 80B weights and touches
    about 3B of them for each token it produces.
*/
enum class MLPKind      { TwoMatrix, SwiGLU, MoE };
enum class ActKind      { GeluTanh, SiLU };
enum class LinearLayout { OutIn, InOut };      // nn.Linear vs GPT-2's Conv1D


/*
    NameMap:
    - every tensor name the loader might want, as a format string. "{L}" is
      replaced with the layer index. An empty entry means the model does not
      have that tensor, which is how optional pieces (biases, QK-norm, a
      separate lm_head) are expressed without a flag for each
*/
struct NameMap {
    std::string embed, posEmbed, lmHead;
    std::string finalNorm, finalNormBias;

    std::string inputNorm, inputNormBias;
    std::string postAttnNorm, postAttnNormBias;

    std::string q, k, v, o, qkv;               // qkv when the three are fused
    std::string qBias, kBias, vBias, oBias, qkvBias;
    std::string qNorm, kNorm;

    std::string gate, up, down, gateUp;        // gateUp when gate and up fuse
    std::string upBias, downBias;

    /* Gated DeltaNet layers. Empty on every architecture that has none */
    std::string linQKV, linA, linB, linZ;
    std::string linConv, linALog, linDtBias, linNorm, linOut;

    /* Mixture of experts. The expert templates take {E} as well as {L} */
    std::string router;                        // picks which experts run
    std::string expertGate, expertUp, expertDown;
    std::string sharedGate, sharedUp, sharedDown;
    std::string sharedScale;                   // [1, hidden], gates the shared expert
    std::string routerBias;                    // added to the scores when choosing only

    /* Kimi Delta Attention: q, k and v each with their own short convolution,
       and low-rank projections for the forget gate (f) and output gate (g).
       linB, linALog, linDtBias, linNorm and linOut are shared with the above */
    std::string linQ, linK, linV, linConvQ, linConvK, linConvV;
    std::string linFA, linFB, linGA, linGB;

    /* Multi-head latent attention */
    std::string mlaQA, mlaQANorm, mlaQB;       // query, through a low-rank bottleneck
    std::string mlaKVA, mlaKVANorm, mlaKVB;    // the shared latent, and its expansion

    /* the sparse-attention indexer that picks which keys a query may see */
    std::string idxQB, idxK, idxKNorm, idxKNormBias, idxWeights, idxGate, idxApe;

    /* hyper-connections, one set in front of each half of a layer */
    std::string hcAttnFn, hcAttnBase, hcAttnScale;
    std::string hcFfnFn, hcFfnBase, hcFfnScale;

    /* Qwen4's gated residuals: the low-rank kind of hyper-connection. The
       model-level mixer that ends the stack has no {L} and no inject */
    std::string grAttnNorm, grAttnDown, grAttnUp, grAttnInject;
    std::string grFfnNorm,  grFfnDown,  grFfnUp,  grFfnInject;
    std::string grMixNorm,  grMixDown,  grMixUp;

    /* Qwen4's per-layer embedding: a hashed n-gram table, sharded with {E}
       or whole, and what turns its rows into an update for every stream */
    std::string pleShard, pleTable;
    std::string pleKey, pleValue, pleNormKey, pleNormQuery, pleNormConv, pleConv;

    /* Qwen4's query-selective attention indexer, on its attention layers */
    std::string qsaQK, qsaQNorm, qsaKNorm;
};


/*
    ConfigKeys:
    - config.json does not agree on field names either. GPT-2 says n_layer
      where everything since says num_hidden_layers
*/
struct ConfigKeys {
    std::string nLayer   = "num_hidden_layers";
    std::string nHead    = "num_attention_heads";
    std::string nKVHead  = "num_key_value_heads";
    std::string hidden   = "hidden_size";
    std::string headDim  = "head_dim";
    std::string interm   = "intermediate_size";
    std::string vocab    = "vocab_size";
    std::string maxPos   = "max_position_embeddings";
    std::string normEps  = "rms_norm_eps";
    std::string ropeBase = "rope_theta";
    std::string tied     = "tie_word_embeddings";
};


struct ArchSpec {
    std::string  modelType;

    NormKind     norm   = NormKind::RMSNorm;
    PosKind      pos    = PosKind::RoPE;
    MLPKind      mlp    = MLPKind::SwiGLU;
    ActKind      act    = ActKind::SiLU;
    LinearLayout layout = LinearLayout::OutIn;

    bool         qkNorm     = false;
    bool         tiedByDefault = false;

    /*
        attnOutputGate: q_proj emits twice the query width, the second half of
        each head being a gate applied to that head's attention output.
        The two halves INTERLEAVE per head rather than splitting the whole
        matrix in two, which is easy to get wrong and silently wrong if you do.
    */
    bool         attnOutputGate = false;

    /*
        normWeightOffset: what is added to a norm's weight before it scales.
        Almost every model stores the scale directly and this stays 0. The
        qwen3_5 family stores it as a DEVIATION from one, initialised to
        zero, and computes (1 + w) - so reading it directly multiplies every
        activation by zero and the whole model silently outputs nothing.
        Note it applies to the ordinary norms only; the gated norm inside a
        linear-attention layer stores its scale the usual way.
    */
    float        normWeightOffset = 0.0f;

    /*
        linFusedQKVZ: the linear-attention input projections arrive as two
        matrices rather than four - one holding q, k, v and z, the other b
        and a - and both are laid out PER KEY HEAD rather than as whole
        blocks, so they have to be de-interleaved rather than simply sliced.
    */
    bool         linFusedQKVZ = false;

    /*
        Which mixer config.json's layer_types means. "linear_attention" is
        Gated DeltaNet to Qwen and Kimi Delta Attention to GLM, and every
        other entry is whichever softmax attention the architecture has
    */
    MixerKind    linearMixer    = MixerKind::GatedDeltaNet;
    MixerKind    attentionMixer = MixerKind::Attention;

    /* some tensor names sit under model.language_model. rather than model. */
    std::vector<std::string> prefixCandidates;

    /* branches of the checkpoint to read past entirely */
    std::vector<std::string> skipPrefixes;

    /* tensors left in the file and read a row at a time (ModelWeights::diskPatterns) */
    std::vector<std::string> diskPatterns;

    ConfigKeys   keys;
    NameMap      names;

    /* the numpy references dump under different names, so the trace follows
       whichever this model's oracle uses */
    std::string  tracePrefix    = "l{L}.";
    std::string  traceFinalNorm = "norm";
};


/* swaps the leading "model." of a template for whatever the file uses */
inline std::string applyPrefix(const std::string& tmpl, const std::string& prefix) {
    const std::string base = "model.";
    if (prefix == base || tmpl.compare(0, base.size(), base) != 0) return tmpl;
    return prefix + tmpl.substr(base.size());
}

/* expand("model.layers.{L}.mlp.up_proj.weight", 7) */
inline std::string expandName(const std::string& tmpl, size_t layer) {
    const size_t at = tmpl.find("{L}");
    if (at == std::string::npos) return tmpl;
    return tmpl.substr(0, at) + std::to_string(layer) + tmpl.substr(at + 3);
}

/* and again for the expert index, which only mixture-of-experts names carry */
inline std::string expandExpert(const std::string& tmpl, size_t expert) {
    const size_t at = tmpl.find("{E}");
    if (at == std::string::npos) return tmpl;
    return tmpl.substr(0, at) + std::to_string(expert) + tmpl.substr(at + 3);
}


/* ========================================================================= //
    The registry
// ========================================================================= */

/*
    llamaFamily():
    - the shape everything modern shares: RMSNorm, RoPE, SwiGLU, GQA, split
      projections, no biases anywhere. llama, mistral, qwen2 and qwen3 differ
      from this only in numbers and in whether QK-norm is present
*/
inline ArchSpec llamaFamily(const std::string& type) {
    ArchSpec s;
    s.modelType = type;

    s.names.embed         = "model.embed_tokens.weight";
    s.names.lmHead        = "lm_head.weight";
    s.names.finalNorm     = "model.norm.weight";

    s.names.inputNorm     = "model.layers.{L}.input_layernorm.weight";
    s.names.postAttnNorm  = "model.layers.{L}.post_attention_layernorm.weight";

    s.names.q             = "model.layers.{L}.self_attn.q_proj.weight";
    s.names.k             = "model.layers.{L}.self_attn.k_proj.weight";
    s.names.v             = "model.layers.{L}.self_attn.v_proj.weight";
    s.names.o             = "model.layers.{L}.self_attn.o_proj.weight";

    s.names.gate          = "model.layers.{L}.mlp.gate_proj.weight";
    s.names.up            = "model.layers.{L}.mlp.up_proj.weight";
    s.names.down          = "model.layers.{L}.mlp.down_proj.weight";

    return s;
}

inline ArchSpec qwen3Spec() {
    ArchSpec s = llamaFamily("qwen3");
    // the one thing Qwen3 adds: RMSNorm per head on Q and K, before RoPE
    s.qkNorm      = true;
    s.names.qNorm = "model.layers.{L}.self_attn.q_norm.weight";
    s.names.kNorm = "model.layers.{L}.self_attn.k_norm.weight";
    return s;
}

inline ArchSpec qwen2Spec() {
    ArchSpec s = llamaFamily("qwen2");
    // Qwen2 is the same but carries biases on the attention projections
    s.names.qBias = "model.layers.{L}.self_attn.q_proj.bias";
    s.names.kBias = "model.layers.{L}.self_attn.k_proj.bias";
    s.names.vBias = "model.layers.{L}.self_attn.v_proj.bias";
    return s;
}

inline ArchSpec phi3Spec() {
    ArchSpec s = llamaFamily("phi3");
    // Phi-3 fuses q/k/v into one matrix and gate/up into another
    s.names.q = s.names.k = s.names.v = "";
    s.names.qkv    = "model.layers.{L}.self_attn.qkv_proj.weight";
    s.names.gate   = s.names.up = "";
    s.names.gateUp = "model.layers.{L}.mlp.gate_up_proj.weight";
    return s;
}

/*
    gpt2Spec():
    - the odd one out, and the reason this abstraction is worth trusting.
      Conv1D weights stored [in,out], learned absolute positions rather than
      RoPE, LayerNorm with a bias rather than RMSNorm, a fused c_attn, a
      two-matrix GELU feed forward, and biases on everything
*/
/*
    qwen35Spec():
    - the qwen3_5 family. Three quarters of its layers replace softmax
      attention with a Gated DeltaNet recurrence, and the ones that keep
      attention add an output gate and rotate only part of each head.
    - the multimodal checkpoints nest the text tower under
      model.language_model., the text-only ones do not, so both prefixes are
      tried
*/
inline ArchSpec qwen35Spec(const std::string& type) {
    ArchSpec s = llamaFamily(type);

    s.qkNorm = true;
    s.attnOutputGate = true;
    s.normWeightOffset = 1.0f;
    s.prefixCandidates = {"model.", "model.language_model."};
    /* a multimodal checkpoint's vision tower is VisionTower's to read */
    s.skipPrefixes = {"model.visual.", "visual."};

    s.names.qNorm = "model.layers.{L}.self_attn.q_norm.weight";
    s.names.kNorm = "model.layers.{L}.self_attn.k_norm.weight";

    s.names.linQKV    = "model.layers.{L}.linear_attn.in_proj_qkv.weight";
    s.names.linA      = "model.layers.{L}.linear_attn.in_proj_a.weight";
    s.names.linB      = "model.layers.{L}.linear_attn.in_proj_b.weight";
    s.names.linZ      = "model.layers.{L}.linear_attn.in_proj_z.weight";
    s.names.linConv   = "model.layers.{L}.linear_attn.conv1d.weight";
    s.names.linALog   = "model.layers.{L}.linear_attn.A_log";
    s.names.linDtBias = "model.layers.{L}.linear_attn.dt_bias";
    s.names.linNorm   = "model.layers.{L}.linear_attn.norm.weight";
    s.names.linOut    = "model.layers.{L}.linear_attn.out_proj.weight";

    return s;
}

/*
    qwen3NextSpec():
    - the same alternating shape as qwen3_5, with two differences that matter.
      The linear-attention inputs arrive fused and interleaved per key head
      rather than as four separate matrices, and the feed forward is a bank
      of 512 experts of which ten run per token.
    - which layers attend is given as a stride rather than a list, and the
      checkpoint carries a speculative-decoding head that is read past
*/
inline ArchSpec qwen3NextSpec() {
    ArchSpec s = qwen35Spec("qwen3_next");

    s.mlp = MLPKind::MoE;
    s.linFusedQKVZ = true;
    s.prefixCandidates = {"model."};
    s.skipPrefixes = {"mtp."};

    s.names.linQKV = "model.layers.{L}.linear_attn.in_proj_qkvz.weight";
    s.names.linA   = "model.layers.{L}.linear_attn.in_proj_ba.weight";
    s.names.linB.clear();                  // folded into in_proj_ba
    s.names.linZ.clear();                  // folded into in_proj_qkvz

    s.names.router      = "model.layers.{L}.mlp.gate.weight";
    s.names.expertGate  = "model.layers.{L}.mlp.experts.{E}.gate_proj.weight";
    s.names.expertUp    = "model.layers.{L}.mlp.experts.{E}.up_proj.weight";
    s.names.expertDown  = "model.layers.{L}.mlp.experts.{E}.down_proj.weight";
    s.names.sharedGate  = "model.layers.{L}.mlp.shared_expert.gate_proj.weight";
    s.names.sharedUp    = "model.layers.{L}.mlp.shared_expert.up_proj.weight";
    s.names.sharedDown  = "model.layers.{L}.mlp.shared_expert.down_proj.weight";
    s.names.sharedScale = "model.layers.{L}.mlp.shared_expert_gate.weight";

    /* the dense gate/up/down templates would otherwise still be inherited */
    s.names.gate.clear();
    s.names.up.clear();
    s.names.down.clear();

    return s;
}

/*
    qwen4MoeSpec(type):
    - Qwen4-35B-A3B. Qwen3.5's hybrid of Gated DeltaNet and gated attention,
      and Qwen3-Next's bank of experts with a gated shared expert, plus three
      things neither has:
        * the residual is four streams wide, and "gated residuals" - a
          low-rank cousin of GLM's hyper-connections - collapse them into a
          block's input and inject its output back. Their per-stream norm is
          the only norm there is: no input, post-attention or final norm.
        * one layer adds a per-layer embedding: hashed 2- and 3-grams of the
          token ids looked up in a table of 160 million rows. That table is
          most of the 35B parameters, and each token reads 16 of its rows, so
          it is left on disk and read a row at a time.
        * attention past a 2048-token budget sees only the groups of keys an
          indexer scores highest. Below the budget it is ordinary attention.
    - the experts arrive stacked, gate_up_proj [E, 2M, H]; the shard reader
      enters them as the per-expert matrices named here
    - the text tower sits under model.language_model.; the vision tower and
      the speculative-decoding head are read past
*/
inline ArchSpec qwen4MoeSpec(const std::string& type) {
    ArchSpec s = qwen35Spec(type);
    s.mlp = MLPKind::MoE;
    s.prefixCandidates = {"model.language_model.", "model."};
    s.skipPrefixes = {"mtp.", "model.visual.", "visual."};
    s.diskPatterns = {"ngram_embedding."};

    s.names.inputNorm.clear();
    s.names.postAttnNorm.clear();
    s.names.finalNorm.clear();

    s.names.router      = "model.layers.{L}.mlp.gate.weight";
    s.names.expertGate  = "model.layers.{L}.mlp.experts.{E}.gate_proj.weight";
    s.names.expertUp    = "model.layers.{L}.mlp.experts.{E}.up_proj.weight";
    s.names.expertDown  = "model.layers.{L}.mlp.experts.{E}.down_proj.weight";
    s.names.sharedGate  = "model.layers.{L}.mlp.shared_expert.gate_proj.weight";
    s.names.sharedUp    = "model.layers.{L}.mlp.shared_expert.up_proj.weight";
    s.names.sharedDown  = "model.layers.{L}.mlp.shared_expert.down_proj.weight";
    s.names.sharedScale = "model.layers.{L}.mlp.shared_expert_gate.weight";
    s.names.gate.clear();
    s.names.up.clear();
    s.names.down.clear();

    const std::string A = "model.layers.{L}.attn_hyper_connection.";
    const std::string F = "model.layers.{L}.mlp_hyper_connection.";
    const std::string M = "model.hyper_connection_mixer.";
    s.names.grAttnNorm   = A + "hc_norm.weight";
    s.names.grAttnDown   = A + "input_mix_weight_down.weight";
    s.names.grAttnUp     = A + "input_mix_weight_up.weight";
    s.names.grAttnInject = A + "block_inject_weight.weight";
    s.names.grFfnNorm    = F + "hc_norm.weight";
    s.names.grFfnDown    = F + "input_mix_weight_down.weight";
    s.names.grFfnUp      = F + "input_mix_weight_up.weight";
    s.names.grFfnInject  = F + "block_inject_weight.weight";
    s.names.grMixNorm    = M + "hc_norm.weight";
    s.names.grMixDown    = M + "input_mix_weight_down.weight";
    s.names.grMixUp      = M + "input_mix_weight_up.weight";

    const std::string P = "model.layers.{L}.ple.";
    s.names.pleShard     = P + "ple_embedding.ngram_embedding.shard_{E}.weight";
    s.names.pleTable     = P + "ple_embedding.ngram_embedding.weight";
    s.names.pleKey       = P + "key_proj.weight";
    s.names.pleValue     = P + "value_proj.weight";
    s.names.pleNormKey   = P + "norm_key.weight";
    s.names.pleNormQuery = P + "norm_query.weight";
    s.names.pleNormConv  = P + "norm_conv.weight";
    s.names.pleConv      = P + "conv1d.weight";

    s.names.qsaQK    = "model.layers.{L}.self_attn.indexer.index_qk_proj.weight";
    s.names.qsaQNorm = "model.layers.{L}.self_attn.indexer.q_layernorm.weight";
    s.names.qsaKNorm = "model.layers.{L}.self_attn.indexer.k_layernorm.weight";
    return s;
}

/*
    qwen3MoeSpec():
    - Qwen3's attention, unchanged, with the feed forward replaced by a bank
      of experts on every layer. A strict subset of what Qwen3-Next needs:
      no Gated DeltaNet, no hybrid layer schedule, and - the one thing that
      had to become optional to run it - no shared expert. The router and
      expert tensors are named exactly as Next names them.
    - 30B parameters of which ~3B run per token, which is what makes it the
      model where the CPU is competitive with the card: a decode step reads
      the eight experts it chose and not the hundred and twenty it did not
*/
inline ArchSpec qwen3MoeSpec() {
    ArchSpec s = qwen3Spec();
    s.modelType = "qwen3_moe";
    s.mlp       = MLPKind::MoE;

    s.names.router      = "model.layers.{L}.mlp.gate.weight";
    s.names.expertGate  = "model.layers.{L}.mlp.experts.{E}.gate_proj.weight";
    s.names.expertUp    = "model.layers.{L}.mlp.experts.{E}.up_proj.weight";
    s.names.expertDown  = "model.layers.{L}.mlp.experts.{E}.down_proj.weight";
    // no shared expert: sharedGate/Up/Down/Scale stay empty on purpose

    s.names.gate.clear();
    s.names.up.clear();
    s.names.down.clear();
    return s;
}

// Mixtral uses the same normalized top-k router, with different expert names.
inline ArchSpec mixtralSpec() {
    ArchSpec s = qwen3MoeSpec();
    s.modelType = "mixtral";
    s.qkNorm = false;
    s.names.qNorm.clear(); s.names.kNorm.clear();
    s.names.router = "model.layers.{L}.block_sparse_moe.gate.weight";
    s.names.expertGate = "model.layers.{L}.block_sparse_moe.experts.{E}.w1.weight";
    s.names.expertUp = "model.layers.{L}.block_sparse_moe.experts.{E}.w3.weight";
    s.names.expertDown = "model.layers.{L}.block_sparse_moe.experts.{E}.w2.weight";
    return s;
}

inline ArchSpec qwen2MoeSpec() {
    ArchSpec s = qwen2Spec();
    s.modelType = "qwen2_moe";
    s.mlp = MLPKind::MoE;
    const ArchSpec experts = qwen3NextSpec();
    s.names.router = experts.names.router;
    s.names.expertGate = experts.names.expertGate;
    s.names.expertUp = experts.names.expertUp;
    s.names.expertDown = experts.names.expertDown;
    s.names.sharedGate = experts.names.sharedGate;
    s.names.sharedUp = experts.names.sharedUp;
    s.names.sharedDown = experts.names.sharedDown;
    s.names.sharedScale = experts.names.sharedScale;
    // Keep the dense templates for mlp_only_layers and decoder_sparse_step.
    return s;
}

/*
    glm5NextSpec():
    - GLM-5.3-Flash. Three of every four layers are Kimi Delta Attention and
      the fourth is multi-head latent attention, sparse past a couple of
      thousand tokens. After the first three layers the feed forward is 288
      experts routed by sigmoid rather than softmax, plus one shared expert.
    - the residual stream is four streams wide. Each half of a layer
      collapses them into one input and spreads its output back across
      them, through weights it computes from the streams themselves - see
      hcCollapse.
    - it is multimodal, so the text tower sits under model.language_model.
      and the vision tower under model.visual. is never read. The extra
      layer past num_hidden_layers is a speculative-decoding head, also
      read past
*/
inline ArchSpec glm5NextSpec(const std::string& type) {
    ArchSpec s = llamaFamily(type);
    s.modelType      = type;
    s.mlp            = MLPKind::MoE;
    s.linearMixer    = MixerKind::KimiDelta;
    s.attentionMixer = MixerKind::LatentAttention;
    s.prefixCandidates = {"model.language_model.", "model."};
    s.skipPrefixes     = {"model.visual."};

    const std::string A = "model.layers.{L}.self_attn.";

    s.names.q.clear();
    s.names.k.clear();
    s.names.v.clear();
    s.names.o = A + "o_proj.weight";

    s.names.linQ      = A + "q_proj.weight";
    s.names.linK      = A + "k_proj.weight";
    s.names.linV      = A + "v_proj.weight";
    s.names.linConvQ  = A + "q_conv1d.weight";
    s.names.linConvK  = A + "k_conv1d.weight";
    s.names.linConvV  = A + "v_conv1d.weight";
    s.names.linFA     = A + "f_a_proj.weight";
    s.names.linFB     = A + "f_b_proj.weight";
    s.names.linGA     = A + "g_a_proj.weight";
    s.names.linGB     = A + "g_b_proj.weight";
    s.names.linB      = A + "b_proj.weight";
    s.names.linALog   = A + "A_log";
    s.names.linDtBias = A + "dt_bias";
    s.names.linNorm   = A + "o_norm.weight";
    s.names.linOut    = A + "o_proj.weight";

    s.names.mlaQA      = A + "q_a_proj.weight";
    s.names.mlaQANorm  = A + "q_a_layernorm.weight";
    s.names.mlaQB      = A + "q_b_proj.weight";
    s.names.mlaKVA     = A + "kv_a_proj_with_mqa.weight";
    s.names.mlaKVANorm = A + "kv_a_layernorm.weight";
    s.names.mlaKVB     = A + "kv_b_proj.weight";

    s.names.idxQB        = A + "indexer.wq_b.weight";
    s.names.idxK         = A + "indexer.wk.weight";
    s.names.idxKNorm     = A + "indexer.k_norm.weight";
    s.names.idxKNormBias = A + "indexer.k_norm.bias";
    s.names.idxWeights   = A + "indexer.weights_proj.weight";
    s.names.idxGate      = A + "indexer.index_kpool_compress_gate";
    s.names.idxApe       = A + "indexer.index_kpool_compress_ape";

    s.names.hcAttnFn    = "model.layers.{L}.hc_attn_fn";
    s.names.hcAttnBase  = "model.layers.{L}.hc_attn_base";
    s.names.hcAttnScale = "model.layers.{L}.hc_attn_scale";
    s.names.hcFfnFn     = "model.layers.{L}.hc_ffn_fn";
    s.names.hcFfnBase   = "model.layers.{L}.hc_ffn_base";
    s.names.hcFfnScale  = "model.layers.{L}.hc_ffn_scale";

    /* the first few layers keep a dense feed forward under the llama names,
       so gate/up/down are kept; the rest are experts */
    s.names.router      = "model.layers.{L}.mlp.gate.weight";
    s.names.routerBias  = "model.layers.{L}.mlp.gate.e_score_correction_bias";
    s.names.expertGate  = "model.layers.{L}.mlp.experts.{E}.gate_proj.weight";
    s.names.expertUp    = "model.layers.{L}.mlp.experts.{E}.up_proj.weight";
    s.names.expertDown  = "model.layers.{L}.mlp.experts.{E}.down_proj.weight";
    s.names.sharedGate  = "model.layers.{L}.mlp.shared_experts.gate_proj.weight";
    s.names.sharedUp    = "model.layers.{L}.mlp.shared_experts.up_proj.weight";
    s.names.sharedDown  = "model.layers.{L}.mlp.shared_experts.down_proj.weight";
    // no sharedScale: the shared expert's output is added in ungated

    return s;
}

inline ArchSpec gpt2Spec() {
    ArchSpec s;
    s.modelType = "gpt2";

    s.norm   = NormKind::LayerNorm;
    s.pos    = PosKind::Learned;
    s.mlp    = MLPKind::TwoMatrix;
    s.act    = ActKind::GeluTanh;
    s.layout = LinearLayout::InOut;
    s.tiedByDefault = true;

    s.keys.nLayer  = "n_layer";
    s.keys.nHead   = "n_head";
    s.keys.nKVHead = "n_head";
    s.keys.hidden  = "n_embd";
    s.keys.headDim = "";                      // derived from hidden / heads
    s.keys.interm  = "";                      // 4 * hidden
    s.keys.maxPos  = "n_positions";
    s.keys.normEps = "layer_norm_epsilon";
    s.keys.ropeBase = "";

    s.names.embed          = "wte.weight";
    s.names.posEmbed       = "wpe.weight";
    s.names.lmHead         = "";              // tied to wte
    s.names.finalNorm      = "ln_f.weight";
    s.names.finalNormBias  = "ln_f.bias";

    s.names.inputNorm         = "h.{L}.ln_1.weight";
    s.names.inputNormBias     = "h.{L}.ln_1.bias";
    s.names.postAttnNorm      = "h.{L}.ln_2.weight";
    s.names.postAttnNormBias  = "h.{L}.ln_2.bias";

    s.names.qkv      = "h.{L}.attn.c_attn.weight";
    s.names.qkvBias  = "h.{L}.attn.c_attn.bias";
    s.names.o        = "h.{L}.attn.c_proj.weight";
    s.names.oBias    = "h.{L}.attn.c_proj.bias";

    s.names.up       = "h.{L}.mlp.c_fc.weight";
    s.names.upBias   = "h.{L}.mlp.c_fc.bias";
    s.names.down     = "h.{L}.mlp.c_proj.weight";
    s.names.downBias = "h.{L}.mlp.c_proj.bias";

    s.tracePrefix    = "h.{L}.";
    s.traceFinalNorm = "lnf";

    return s;
}

inline const std::vector<ArchSpec>& specRegistry() {
    static const std::vector<ArchSpec> all = {
        gpt2Spec(),
        qwen3Spec(),
        qwen2Spec(),
        phi3Spec(),
        llamaFamily("llama"),
        llamaFamily("mistral"),
        qwen35Spec("qwen3_5"),
        qwen35Spec("qwen3_5_text"),
        qwen3NextSpec(),
        qwen3MoeSpec(),
        qwen4MoeSpec("qwen4_moe"),
        qwen4MoeSpec("qwen4_moe_text"),
        mixtralSpec(),
        qwen2MoeSpec(),
        glm5NextSpec("glm5_next"),
        glm5NextSpec("glm5_next_text"),
    };
    return all;
}

inline const ArchSpec* specFor(const std::string& modelType) {
    for (const ArchSpec& s : specRegistry()) if (s.modelType == modelType) return &s;
    return nullptr;
}

/*
    skippedPrefixes(spec, text):
    - the spec's own list, plus any speculative-decoding layers stacked past
      num_hidden_layers. DeepSeek-style checkpoints number those as ordinary
      layers - GLM-5.3's is layers.45 - so they cannot be named in advance,
      only counted from the config. Both prefixes are listed because which
      one the file uses is not known until it has been opened
*/
inline std::vector<std::string> skippedPrefixes(const ArchSpec& spec,
                                                const files::json::Value& text) {
    std::vector<std::string> out = spec.skipPrefixes;

    const size_t layers = text["num_hidden_layers"].asSize(0);
    const size_t extra  = text["num_nextn_predict_layers"].asSize(0);
    for (size_t i = layers; layers > 0 && i < layers + extra; ++i)
        for (const char* p : {"model.layers.", "model.language_model.layers."})
            out.push_back(std::string(p) + std::to_string(i) + ".");

    return out;
}


/* ========================================================================= //
    Config
// ========================================================================= */

struct LocalConfig {
    size_t nLayer = 0, nHead = 0, nKVHead = 0, headDim = 0;
    size_t hidden = 0, intermediate = 0, vocab = 0, maxPositions = 2048;
    float  normEps = 1e-5f;
    float  ropeTheta = 10000.0f;
    bool   tied = false;

    /*
        Only a fraction of each head's dimensions are rotated when this is
        below 1. Qwen3.5 rotates a quarter of 256, so 64 dims carry position
        and the remaining 192 are left alone
    */
    float  partialRotary = 1.0f;
    std::vector<float> rotaryFrequencies;

    /*
        Multimodal RoPE. A vision-language model gives every token three
        positions - time, height, width - and each rotary frequency follows
        one of them: ropeAxis[j] is 0, 1 or 2. For text all three are the
        same number, so this changes nothing until an image is in the
        sequence; then an image token's height and width positions are its
        row and column in the image. Empty when the model has no M-RoPE.
    */
    std::vector<uint8_t> ropeAxis;
    std::vector<size_t> attentionWindows;
    std::string error;

    size_t attentionWindow(size_t layer) const {
        return layer < attentionWindows.size() ? attentionWindows[layer] : 0;
    }

    /* what an untrained matrix is drawn from, for the synthetic loader */
    float  initRange = 0.02f;

    /* Gated DeltaNet, when any layer uses it */
    size_t linKeyHeads = 0, linValueHeads = 0;
    size_t linKeyDim = 0, linValueDim = 0, convKernel = 0;

    /*
        Mixture of experts. numExperts is how many the layer holds,
        expertsPerToken how many actually run for each token
    */
    size_t numExperts = 0, expertsPerToken = 0;
    size_t moeIntermediate = 0, sharedIntermediate = 0;
    bool   normTopK = true;

    /*
        DeepSeek-style routing, which GLM uses: each expert's score is a
        sigmoid rather than a share of a softmax, a learned bias decides
        which experts are CHOSEN without entering the weights they get, and
        the chosen weights are scaled up by a constant afterwards. Groups
        let the choice be confined to the best few blocks of experts first;
        one group is the same as no grouping at all
    */
    bool   sigmoidRouter = false;
    float  routedScaling = 1.0f;
    size_t expertGroups = 1, groupsPerToken = 1;

    /* layers that keep a dense feed forward in an otherwise-MoE model */
    std::vector<bool> denseFFN;

    /* SwiGLU inputs clamped to this, 0 meaning not at all */
    float  swigluLimit = 0.0f;

    /*
        Kimi Delta Attention reuses the Gated DeltaNet sizes above, with
        keys and values the same width. The forget gate is bounded below:
        decay = exp(lower * sigmoid(...)), so a channel can never forget
        faster than e^lower per token
    */
    bool   linSafeGate = false;
    float  linLowerBound = -5.0f;

    /*
        Multi-head latent attention. Every head's key and value are expanded
        out of one kvLoraRank-wide latent per token, and it is the latent
        that is cached - 512 floats a token where ordinary attention would
        keep 64 heads x 512
    */
    size_t qLoraRank = 0, kvLoraRank = 0;
    size_t qkNopeDim = 0, qkRopeDim = 0, vHeadDim = 0;

    /*
        The sparse-attention indexer: past indexTopK keys, a query attends
        only to those it scores highest. Keys are scored in pools of
        indexKPool at a time, and indexTail adds the unfinished pool at the
        end whatever it scores
    */
    size_t indexHeads = 0, indexHeadDim = 0, indexTopK = 0, indexKPool = 1;
    bool   indexTail = true;
    std::vector<bool> indexShared;      // per layer: reuse the last full one's choice

    /* hyper-connections: how many residual streams, 1 meaning the usual one */
    size_t hcMult = 1, hcIters = 20;
    float  hcEps = 1e-6f;

    /*
        Qwen4's gated residuals in place of GLM's: hcRank is the width of the
        bottleneck the stream gates are computed through, and zero means the
        streams are GLM's Sinkhorn-mixed kind instead
    */
    size_t hcRank = 0;

    /* the gate on a Gated DeltaNet layer's output norm: SiLU in Qwen3.5,
       a sigmoid in Qwen4 */
    bool   linGateSigmoid = false;

    /*
        Qwen4's per-layer embedding. pleIndex says, per layer, which entry of
        ple_layer_ids it is (-1 for none) - that index also seeds the hashes
        and picks the table sizes. Each token's 2- and 3-grams are hashed
        into headsPerNgram tables apiece, of ngramVocabBase-odd rows each
    */
    std::vector<int> pleIndex;
    size_t pleDim = 0, pleConvKernel = 0;
    size_t ngramSize = 0, headsPerNgram = 0, ngramVocabBase = 0, ngramDivisor = 1;
    uint64_t ngramSeed = 1234;
    size_t eosToken = 0;

    size_t ngramHeads() const { return ngramSize > 1 ? (ngramSize - 1) * headsPerNgram : 0; }
    bool   hasPLE() const {
        for (int i : pleIndex) if (i >= 0) return true;
        return false;
    }

    /*
        Qwen4's query-selective attention: keys pooled qsaCompress at a time
        and scored by a small multi-head indexer; once more than qsaBudget
        keys are complete, a query sees only the best qsaBudget of them plus
        the pool still filling
    */
    size_t qsaHeads = 0, qsaKVHeads = 0, qsaHeadDim = 0, qsaBudget = 0, qsaCompress = 1;

    std::vector<MixerKind> mixers;      // one per layer

    size_t linKeyWidth()   const { return linKeyHeads * linKeyDim; }
    size_t linValueWidth() const { return linValueHeads * linValueDim; }
    size_t linConvWidth()  const { return linKeyWidth() * 2 + linValueWidth(); }
    size_t linGroup()      const { return linValueHeads / linKeyHeads; }

    bool isMoE() const { return numExperts > 0 && expertsPerToken > 0; }

    bool denseLayer(size_t layer) const {
        return layer < denseFFN.size() && denseFFN[layer];
    }

    size_t streams() const { return hcMult > 1 ? hcMult : 1; }

    bool hasLinearLayers() const {
        for (MixerKind m : mixers)
            if (m == MixerKind::GatedDeltaNet || m == MixerKind::KimiDelta) return true;
        return false;
    }

    bool hasLatentLayers() const {
        for (MixerKind m : mixers) if (m == MixerKind::LatentAttention) return true;
        return false;
    }
    size_t rotaryDims() const {
        const size_t d = static_cast<size_t>(float(headDim) * partialRotary);
        return (d / 2) * 2;             // rotation works in pairs
    }

    size_t qWidth()  const { return nHead * headDim; }
    size_t kvWidth() const { return nKVHead * headDim; }
    size_t group()   const { return nHead / nKVHead; }

    bool loadFrom(const files::json::Value& c, const ArchSpec& spec) {
        error.clear();
        partialRotary = 1.0f;
        const ConfigKeys& k = spec.keys;

        nLayer  = c[k.nLayer].asSize(0);
        nHead   = c[k.nHead].asSize(0);
        hidden  = c[k.hidden].asSize(0);
        vocab   = c[k.vocab].asSize(0);
        maxPositions = c[k.maxPos].asSize(2048);

        // multi-head is grouped-query with one group, so there is one path
        nKVHead = c[k.nKVHead].asSize(nHead);

        headDim = k.headDim.empty() ? 0 : c[k.headDim].asSize(0);
        if (headDim == 0 && nHead > 0) headDim = hidden / nHead;

        intermediate = k.interm.empty() ? 0 : c[k.interm].asSize(0);
        if (intermediate == 0) intermediate = 4 * hidden;

        initRange = static_cast<float>(c["initializer_range"].asDouble(0.02));
        normEps   = static_cast<float>(c[k.normEps].asDouble(1e-5));
        ropeTheta = k.ropeBase.empty() ? 10000.0f
                                       : static_cast<float>(c[k.ropeBase].asDouble(10000.0));
        tied = c[k.tied].asBool(spec.tiedByDefault);

        /*
            qwen3_5 puts the rotary settings in a nested object rather than at
            the top level, so look there before falling back
        */
        const files::json::Value& rope = c["rope_parameters"];
        /* the nested value wins where both are given, as it does in the
           reference: a config written by transformers can carry a stale
           top-level default beside the one rope_parameters actually uses */
        partialRotary = static_cast<float>(c["partial_rotary_factor"].asDouble(1.0));
        if (rope.isObject()) {
            ropeTheta = static_cast<float>(rope["rope_theta"].asDouble(ropeTheta));
            partialRotary = static_cast<float>(rope["partial_rotary_factor"].asDouble(partialRotary));
        }

        // Resolve static RoPE frequencies once, shared by CPU and Metal.
        // Unknown scaling is rejected rather than silently changing positions.
        const auto& scaling = rope.isObject() ? rope : c["rope_scaling"];
        const std::string ropeType = scaling["rope_type"].asString(scaling["type"].asString("default"));
        const float factor = float(scaling["factor"].asDouble(1.0));
        const float low = float(scaling["low_freq_factor"].asDouble(1.0));
        const float high = float(scaling["high_freq_factor"].asDouble(4.0));
        const float original = float(scaling["original_max_position_embeddings"].asDouble(0));
        if (ropeType != "default" && ropeType != "linear" && ropeType != "llama3") {
            error = "unsupported RoPE scaling: " + ropeType;
            return false;
        }
        if (!std::isfinite(ropeTheta) || ropeTheta <= 0 || !std::isfinite(partialRotary) ||
            partialRotary <= 0 || partialRotary > 1 || !std::isfinite(factor) || factor < 1 ||
            (ropeType == "llama3" && (!std::isfinite(original) || original <= 0 ||
                !std::isfinite(low) || !std::isfinite(high) || low <= 0 || high <= low))) {
            error = "invalid rotary position parameters";
            return false;
        }
        rotaryFrequencies.resize(rotaryDims() / 2);
        for (size_t j = 0; j < rotaryFrequencies.size(); ++j) {
            float frequency = 1.0f / std::pow(ropeTheta, float(2 * j) / float(rotaryDims()));
            if (ropeType == "linear") frequency /= factor;
            if (ropeType == "llama3") {
                const float wavelength = 6.283185307179586f / frequency;
                if (wavelength > original / low) frequency /= factor;
                else if (wavelength >= original / high) {
                    const float blend = (original / wavelength - low) / (high - low);
                    frequency *= (1 - blend) / factor + blend;
                }
            }
            rotaryFrequencies[j] = frequency;
        }

        /*
            mrope_section counts frequencies per axis. Interleaved (Qwen3-VL
            and after) deals them out t, h, w, t, h, w ... until the h and w
            shares run out, the rest going to t; otherwise (Qwen2-VL) each
            axis takes one contiguous run. Both are what the reference's
            recomposition does to its cos and sin tables.
        */
        ropeAxis.clear();
        const auto& section = scaling["mrope_section"];
        if (section.isArray() && section.array.size() == 3) {
            const size_t sec[3] = {section.array[0].asSize(0), section.array[1].asSize(0),
                                   section.array[2].asSize(0)};
            /* absent means interleaved: every model here that has M-RoPE
               is Qwen3.5 or later, whose reference interleaves regardless.
               Interleaving reads only the h and w counts - whatever is left
               is t - so only the contiguous layout has a total to check */
            const bool interleaved = scaling["mrope_interleaved"].asBool(true);
            if (!interleaved && sec[0] + sec[1] + sec[2] != rotaryFrequencies.size()) {
                error = "mrope_section does not add up to the rotary frequencies";
                return false;
            }
            ropeAxis.assign(rotaryFrequencies.size(), 0);
            if (interleaved) {
                for (size_t j = 0; j < ropeAxis.size(); ++j) {
                    if (j % 3 == 1 && j < 3 * sec[1]) ropeAxis[j] = 1;
                    else if (j % 3 == 2 && j < 3 * sec[2]) ropeAxis[j] = 2;
                }
            } else {
                for (size_t j = sec[0]; j < sec[0] + sec[1]; ++j) ropeAxis[j] = 1;
                for (size_t j = sec[0] + sec[1]; j < ropeAxis.size(); ++j) ropeAxis[j] = 2;
            }
        }
        attentionWindows.assign(nLayer, 0);
        const size_t window = c["sliding_window"].asSize(0);
        const bool windowEnabled = c["use_sliding_window"].asBool(true);
        const size_t firstWindow = c["max_window_layers"].asSize(0);
        const auto& layerTypes = c["layer_types"];
        for (size_t i = 0; i < nLayer; ++i) {
            const bool useWindow = layerTypes.isArray() && i < layerTypes.size()
                ? layerTypes[i].asString() == "sliding_attention" : windowEnabled && i >= firstWindow;
            if (useWindow) attentionWindows[i] = window;
        }

        linKeyHeads   = c["linear_num_key_heads"].asSize(0);
        linValueHeads = c["linear_num_value_heads"].asSize(0);
        linKeyDim     = c["linear_key_head_dim"].asSize(0);
        linValueDim   = c["linear_value_head_dim"].asSize(0);
        convKernel    = c["linear_conv_kernel_dim"].asSize(0);

        /* Qwen says num_experts, DeepSeek and GLM say n_routed_experts */
        numExperts         = c["num_experts"].asSize(c["num_local_experts"].asSize(c["n_routed_experts"].asSize(0)));
        expertsPerToken    = c["num_experts_per_tok"].asSize(0);
        moeIntermediate    = c["moe_intermediate_size"].asSize(spec.modelType == "mixtral" ? intermediate : 0);
        sharedIntermediate = c["shared_expert_intermediate_size"].asSize(0);
        normTopK           = c["norm_topk_prob"].asBool(spec.modelType != "qwen2_moe");

        if (sharedIntermediate == 0)
            sharedIntermediate = moeIntermediate * c["n_shared_experts"].asSize(0);

        sigmoidRouter  = c["scoring_func"].asString() == "sigmoid";
        routedScaling  = static_cast<float>(c["routed_scaling_factor"].asDouble(1.0));
        expertGroups   = std::max<size_t>(1, c["n_group"].asSize(1));
        groupsPerToken = std::max<size_t>(1, c["topk_group"].asSize(1));
        swigluLimit    = static_cast<float>(c["swiglu_limit"].asDouble(0.0));

        /* which layers stay dense: a list when there is one, otherwise the
           first first_k_dense_replace of them */
        denseFFN.assign(nLayer, false);
        const files::json::Value& mlpTypes = c["mlp_layer_types"];
        if (mlpTypes.isArray()) {
            for (size_t i = 0; i < mlpTypes.size() && i < nLayer; ++i)
                denseFFN[i] = mlpTypes[i].asString() == "dense";
        } else {
            const size_t firstDense = c["first_k_dense_replace"].asSize(0);
            for (size_t i = 0; i < firstDense && i < nLayer; ++i) denseFFN[i] = true;
        }

        if (spec.modelType == "qwen2_moe") {
            const size_t step = c["decoder_sparse_step"].asSize(1);
            if (!step) { error = "decoder_sparse_step must be positive"; return false; }
            for (size_t i = 0; i < nLayer; ++i) denseFFN[i] = (i + 1) % step != 0;
            const auto& only = c["mlp_only_layers"];
            if (only.isArray()) for (size_t i = 0; i < only.size(); ++i) {
                const size_t layer = only[i].asSize(nLayer);
                if (layer < nLayer) denseFFN[layer] = true;
            }
        }

        /* GLM nests its linear-attention sizes in an object of their own */
        const files::json::Value& lin = c["linear_attn_config"];
        if (lin.isObject()) {
            linKeyHeads = linValueHeads = lin["num_heads"].asSize(0);
            linKeyDim   = linValueDim   = lin["head_dim"].asSize(0);
            convKernel  = lin["short_conv_kernel_size"].asSize(0);

            const files::json::Value& lower = lin["gate_lower_bound"];
            linSafeGate = lower.isNumber() || lin["safe_gate"].asBool(true);
            linLowerBound = static_cast<float>(lower.asDouble(-5.0));
        }

        qLoraRank  = c["q_lora_rank"].asSize(0);
        kvLoraRank = c["kv_lora_rank"].asSize(0);
        qkNopeDim  = c["qk_nope_head_dim"].asSize(0);
        qkRopeDim  = c["qk_rope_head_dim"].asSize(0);
        vHeadDim   = c["v_head_dim"].asSize(0);

        indexHeads   = c["index_n_heads"].asSize(0);
        indexHeadDim = c["index_head_dim"].asSize(0);
        indexTopK    = c["index_topk"].asSize(0);
        indexKPool   = std::max<size_t>(1, c["index_kpool"].asSize(1));
        indexTail    = c["index_kpool_always_select_tail"].asBool(true);

        indexShared.assign(nLayer, false);
        const files::json::Value& idxTypes = c["indexer_types"];
        for (size_t i = 0; idxTypes.isArray() && i < idxTypes.size() && i < nLayer; ++i)
            indexShared[i] = idxTypes[i].asString() == "shared";

        hcMult  = c["mhc"].asBool(true) ? std::max<size_t>(1, c["hc_mult"].asSize(1)) : 1;
        hcIters = std::max<size_t>(1, c["hc_sinkhorn_iters"].asSize(20));
        hcEps   = static_cast<float>(c["hc_eps"].asDouble(1e-6));

        /* Qwen4 counts its streams as hc_count, and gates them through a
           bottleneck hc_lowrank wide */
        if (c["hc_count"].isNumber()) {
            hcMult = std::max<size_t>(1, c["hc_count"].asSize(1));
            hcRank = c["hc_lowrank"].asSize(0);
        }

        linGateSigmoid = c["output_gate_type"].asString() == "sigmoid";

        /* a layer has a per-layer embedding when its number, counting from
           one, is in ple_layer_ids - the reference tests layer_idx + 1 */
        pleIndex.assign(nLayer, -1);
        const files::json::Value& pleIds = c["ple_layer_ids"];
        if (pleIds.isArray()) {
            std::vector<size_t> sorted;
            for (size_t i = 0; i < pleIds.size(); ++i) sorted.push_back(pleIds[i].asSize(0));
            std::sort(sorted.begin(), sorted.end());
            sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
            for (size_t k = 0; k < sorted.size(); ++k)
                if (sorted[k] >= 1 && sorted[k] <= nLayer) pleIndex[sorted[k] - 1] = static_cast<int>(k);
        }
        pleDim         = c["ple_embed_dim"].asSize(0);
        pleConvKernel  = c["ple_conv_kernel_size"].asSize(0);
        ngramSize      = c["ngram_size"].asSize(0);
        headsPerNgram  = c["heads_per_ngram"].asSize(0);
        ngramVocabBase = c["ngram_vocab_size_base"].asSize(0);
        ngramDivisor   = std::max<size_t>(1, c["make_ngram_vocab_size_divisible_by"].asSize(1));
        ngramSeed      = c["seed"].asSize(1234);
        const files::json::Value& eos = c["eos_token_id"];
        eosToken = eos.isArray() ? (eos.size() ? eos[0].asSize(0) : 0) : eos.asSize(0);

        qsaHeads    = c["indexer_n_heads"].asSize(0);
        qsaKVHeads  = c["indexer_kv_heads"].asSize(qsaHeads ? 1 : 0);
        qsaHeadDim  = c["indexer_head_dim"].asSize(0);
        qsaBudget   = c["indexer_budget"].asSize(0);
        qsaCompress = std::max<size_t>(1, c["indexer_compress_ratio"].asSize(1));

        /* layer_types names the mixer for each layer; absent means all
           softmax attention, which is every architecture before this one.
           What "linear" and "not linear" mean is the spec's to say */
        mixers.assign(nLayer, spec.attentionMixer);
        const files::json::Value& types = c["layer_types"];
        if (types.isArray()) {
            for (size_t i = 0; i < types.size() && i < nLayer; ++i)
                if (types[i].asString() == "linear_attention")
                    mixers[i] = spec.linearMixer;
        } else {
            /*
                qwen3_next says the same thing as a stride instead of a list:
                every interval-th layer keeps full attention and the rest are
                linear. Counting from one, so with an interval of 4 it is
                layers 3, 7, 11 ... that attend
            */
            const size_t interval = c["full_attention_interval"].asSize(0);
            if (interval > 1)
                for (size_t i = 0; i < nLayer; ++i)
                    if ((i + 1) % interval != 0) mixers[i] = spec.linearMixer;
        }

        /*
            A latent-attention head is as wide as its expanded key, which is
            not what head_dim says - GLM sets that to the RoPE width, which
            is zero. Nothing reads headDim on these layers, but the summary
            and the checks below should see the real figure
        */
        if (hasLatentLayers()) {
            headDim = qkNopeDim + qkRopeDim;
            if (qLoraRank == 0 || kvLoraRank == 0 || qkNopeDim == 0 || vHeadDim == 0)
                return false;
        }

        if (isMoE() && (moeIntermediate == 0 || expertsPerToken > numExperts))
            return false;

        if (hasPLE() && (ngramSize < 2 || headsPerNgram == 0 || ngramVocabBase < 2
                         || pleDim == 0 || pleDim % ngramHeads() != 0 || pleConvKernel == 0
                         || hcMult < 1))
            return false;

        if (qsaHeads > 0 && (qsaKVHeads != 1 || qsaHeadDim == 0 || qsaBudget < qsaCompress))
            return false;

        if (hasLinearLayers()
            && (linKeyHeads == 0 || linValueHeads == 0 || linKeyDim == 0
                || linValueDim == 0 || convKernel == 0
                || linValueHeads % linKeyHeads != 0))
            return false;

        return nLayer > 0 && nHead > 0 && nKVHead > 0 && headDim > 0
            && hidden > 0 && vocab > 0 && nHead % nKVHead == 0;
    }
};


/* ========================================================================= //
    Weights

    A weight is bfloat16 aliasing the file when the checkpoint is bfloat16,
    and float otherwise. Holding both and dispatching on which is populated
    keeps one call site rather than templating the whole model on dtype.
// ========================================================================= */

/*
    DevDType:
    - what is actually on the card, which the host tensors do not say on
      their own. Kept per weight, so a model with a handful of matrices the
      GPU cannot take is not a special case anywhere - each one falls back
      to the CPU by itself
*/
enum class DevDType { None, F32, BF16, Q8, Q4, Q3, Q2 };


/*
    OffloadPlan:
    - how much of the model to put on the card. Everything by default,
      as much as fits when it will not all go
*/
struct OffloadPlan {
    size_t vramBudget  = 0;                  // 0 = whatever is free, less the reserve
    size_t reserve     = size_t(512) << 20;  // left for scratch and the desktop
    bool   releaseHost = true;
};


struct Weight {
    Tensor<float>       f32;
    Tensor<uint16_t>    bf16;
    quant::QuantTensor  q;
    quant::Fp8Tensor    f8;               // FP8 codes aliasing the file, with tile scales
    Tensor<float>       bias;             // empty when the model has none

    /*
        the same bytes in VRAM. Nothing is converted on the way: the
        quantiser has already run during load, so this is a straight copy
        of the codes and scales the CPU kernels read
    */
    gpu::BufferRef      dev;
    gpu::BufferRef      devScales;        // quantised only
    DevDType            devType = DevDType::None;

    size_t outDim = 0, inDim = 0;

    /* the weight has bytes in system memory, in some form */
    bool hasHost() const {
        return f32.storage != nullptr || bf16.storage != nullptr || q.valid() || f8.valid();
    }

    /*
        the weight exists: on the host, on the device, or both. A matrix
        that went straight to the GPU while loading - or whose host copy
        toDevice released - has no host form and is still there; testing
        hasHost() instead made the forward pass skip the shared expert and
        Qwen4's indexer outright on a fully offloaded model
    */
    bool valid() const { return hasHost() || onDevice(); }
    bool isBF16() const { return bf16.storage != nullptr; }
    bool isQuant() const { return q.valid(); }
    bool isFP8() const { return f8.valid(); }
    bool hasBias() const { return bias.storage != nullptr; }
    bool onDevice() const { return devType != DevDType::None && dev && dev->valid(); }

    /* the codes, without the scales that go with them */
    size_t quantCodeBytes() const {
        return q.outDim * q.rowBytes();
    }
    size_t quantScaleBytes() const {
        return q.outDim * q.blocksPerRow() * sizeof(float);
    }

    /*
        the contiguous block a device copy would be made from. There are no
        FP8 kernels on the card, so an FP8 weight offers none and stays on
        the CPU - quantise with --q8 / --q4 to put those layers on the GPU
    */
    const void* hostBytes() const {
        if (isFP8())   return nullptr;
        if (isQuant()) return q.quants.get();
        if (isBF16())  return bf16.isContiguous() ? bf16.ptr : nullptr;
        if (f32.storage) return f32.isContiguous() ? f32.ptr : nullptr;
        return nullptr;
    }
    size_t deviceBytes() const {
        if (isQuant()) return quantCodeBytes() + quantScaleBytes();
        if (isBF16())  return bf16.numel() * sizeof(uint16_t);
        if (f32.storage) return f32.numel() * sizeof(float);
        return 0;
    }
};


/*
    apply(x, W, out, rows):
    - out[rows, outDim] = x[rows, inDim] @ W^T, plus the bias if there is one.
      Both weight layouts have already been normalised to [out, in] at load,
      so this is the only orientation the kernels ever see
*/
inline void apply(const float* x, const Weight& W, float* out, size_t rows,
                  bool threaded = true) {
    if (W.onDevice()) {
        switch (W.devType) {
            case DevDType::Q4:
                gpu::matmulNTQ4(x, *W.dev, *W.devScales, out, rows, W.inDim, W.outDim);
                break;
            case DevDType::Q3:
                gpu::matmulNTQ3(x, *W.dev, *W.devScales, out, rows, W.inDim, W.outDim);
                break;
            case DevDType::Q2:
                gpu::matmulNTQ2(x, *W.dev, *W.devScales, out, rows, W.inDim, W.outDim);
                break;
            case DevDType::Q8:
                gpu::matmulNTQ8(x, *W.dev, *W.devScales, out, rows, W.inDim, W.outDim);
                break;
            case DevDType::BF16:
                gpu::matmulNTBF16(x, *W.dev, out, rows, W.inDim, W.outDim);
                break;
            default:
                gpu::matmulNT(x, *W.dev, out, rows, W.inDim, W.outDim);
                break;
        }

        /* folded on the host: C has just been copied back anyway, so this
           is one pass over a vector that is already warm rather than a
           second kernel and a second launch */
        if (W.hasBias())
            for (size_t r = 0; r < rows; ++r)
                for (size_t j = 0; j < W.outDim; ++j)
                    out[r * W.outDim + j] += W.bias.ptr[j];
        return;
    }

    /* a prompt: enough rows of x to be worth the register-tiled kernel,
       which takes every weight format through one decode-a-block step */
    if (rows >= kernels::TILE_MIN_ROWS) {
        const size_t K = W.inDim;
        if (W.isQuant())
            kernels::matmulTiled(x, out, rows, K, W.outDim, [&](size_t j, size_t from, size_t n, float* to) {
                quant::dequantRange(W.q, j, from, n, to);
            }, threaded);
        else if (W.isFP8())
            kernels::matmulTiled(x, out, rows, K, W.outDim, [&](size_t j, size_t from, size_t n, float* to) {
                W.f8.dequantRange(j, from, n, to);
            }, threaded);
        else if (W.isBF16())
            kernels::matmulTiled(x, out, rows, K, W.outDim, [&](size_t j, size_t from, size_t n, float* to) {
                const uint16_t* src = W.bf16.ptr + j * K + from;
                for (size_t i = 0; i < n; ++i)
                    to[i] = std::bit_cast<float>(static_cast<uint32_t>(src[i]) << 16);
            }, threaded);
        else
            kernels::matmulTiled(x, out, rows, K, W.outDim, [&](size_t j, size_t from, size_t n, float* to) {
                std::copy(W.f32.ptr + j * K + from, W.f32.ptr + j * K + from + n, to);
            }, threaded);

        if (W.hasBias())
            for (size_t r = 0; r < rows; ++r)
                for (size_t j = 0; j < W.outDim; ++j)
                    out[r * W.outDim + j] += W.bias.ptr[j];
        return;
    }

    if (W.isQuant())
        kernels::matmulNTQuant(x, W.q, out, rows, W.inDim, W.outDim, threaded);
    else if (W.isFP8())
        kernels::matmulNTFP8(x, W.f8, out, rows, W.inDim, W.outDim, threaded);
    else if (W.isBF16())
        kernels::matmulNTBF16(x, W.bf16.ptr, out, rows, W.inDim, W.outDim, threaded);
    else if (W.hasBias())
        kernels::matmulNTBias(x, W.f32.ptr, W.bias.ptr, out, rows, W.inDim, W.outDim, threaded);
    else
        kernels::matmulNT(x, W.f32.ptr, out, rows, W.inDim, W.outDim, threaded);

    // only the plain float kernel folds the bias in, so add it otherwise
    if ((W.isBF16() || W.isQuant() || W.isFP8()) && W.hasBias())
        for (size_t r = 0; r < rows; ++r)
            for (size_t j = 0; j < W.outDim; ++j)
                out[r * W.outDim + j] += W.bias.ptr[j];
}


/* one SwiGLU feed forward: the shape of both a dense MLP and every expert */
struct Expert {
    Weight gate, up, down;
};

/*
    HyperConnection:
    - the weights that turn several residual streams into one block input
      and spread the block's output back across them. fn projects all the
      streams together onto (2 + S) * S numbers per token - S to collapse
      with, S to expand with, S*S to mix the streams among themselves - and
      base and scale are the bias and the three per-kind gains
*/
struct HyperConnection {
    Weight        fn;               // [(2 + S) * S, S * hidden]
    Tensor<float> base;             // [(2 + S) * S]
    Tensor<float> scale;            // [3]
};

/*
    GatedResidual:
    - Qwen4's hyper-connection. Each stream is RMS-normalised on its own,
      the normalised streams decide - through a bottleneck rank wide - a
      sigmoid gate for every one of their values, and the block's input is
      the mean of the gated streams. inject gives each stream its share of
      the block's output on the way back; the mixer that ends the stack has
      none, it only collapses
*/
struct GatedResidual {
    Tensor<float> norm;             // [S * hidden], (1 + w), one hidden-wide group per stream
    Weight        down;             // [rank, S * hidden]
    Weight        up;               // [S * hidden, rank]
    Weight        inject;           // [S, S * hidden]
};

/*
    PerLayerEmbedding:
    - the one layer in Qwen4 that also looks the token ids up again: each
      position's 2- and 3-gram are hashed into 16 tables, the 16 rows read
      are concatenated, and that vector is turned into a gated update for
      every stream. The tables stay in the file (ModelWeights::onDisk)
*/
struct PerLayerEmbedding {
    std::vector<ModelWeights::DiskTensor> tables;   // the shards, in row order
    size_t rowsPerShard = 0, headDim = 0;

    /* derived from the config exactly as the reference derives them */
    std::vector<uint64_t> multipliers;              // one per n-gram position
    std::vector<uint64_t> sizes, offsets;           // per hash head

    Weight        key;              // [S * hidden, pleDim]
    Weight        value;            // [hidden, pleDim]
    Tensor<float> normKey, normQuery, normConv;     // [S * hidden], grouped per stream
    Tensor<float> conv;             // [S * hidden, 1, kernel], depthwise and dilated
};


struct LocalLayer {
    MixerKind     mixer = MixerKind::Attention;

    Tensor<float> inputNorm, inputNormBias;
    Tensor<float> postAttnNorm, postAttnNormBias;
    Tensor<float> qNorm, kNorm;
    Weight q, k, v, o;
    Weight gate, up, down;

    /* Gated DeltaNet, populated only on the layers that use it */
    Weight        linQKV, linA, linB, linZ, linOut;
    Tensor<float> linConv;          // [convWidth, 1, kernel], depthwise
    Tensor<float> linALog, linDtBias, linNorm;

    /*
        Mixture of experts. This is where nearly all of an 80B checkpoint
        actually sits: 512 experts a layer, of which ten run per token
    */
    Weight              router;         // [numExperts, hidden]
    Tensor<float>       routerBias;     // [numExperts], sways the choice only
    Weight              sharedScale;    // [1, hidden], gates the shared expert
    Expert              shared;
    std::vector<Expert> experts;
    bool                moe = false;    // false on the dense layers of an MoE model

    /* Kimi Delta Attention: linB, linALog, linDtBias, linNorm, linOut above
       mean the same things here, and linConv holds q, k and v's kernels
       stacked in that order */
    Weight        linQ, linK, linV, linFA, linFB, linGA, linGB;

    /*
        Multi-head latent attention. kv_b_proj is held as float because it is
        never applied as a matmul: each head's slice of it is folded into the
        query on one side and the output on the other, which is what lets the
        cache hold the latent rather than every head's key and value
    */
    Weight        mlaQA, mlaQB, mlaKVA;
    Tensor<float> mlaQANorm, mlaKVANorm;
    Tensor<float> mlaKVB;           // [heads * (nope + v), kvLoraRank]

    /* the indexer, on the latent-attention layers that run their own */
    Weight        idxQB, idxK, idxWeights, idxGate;
    Tensor<float> idxKNorm, idxKNormBias, idxApe;

    HyperConnection hcAttn, hcFfn;

    /* Qwen4: gated residuals, the per-layer embedding on the layer that has
       one, and the indexer on the attention layers */
    GatedResidual grAttn, grFfn;
    std::shared_ptr<PerLayerEmbedding> ple;
    Weight        qsaQK;            // [(heads + 1) * dim, hidden]
    Tensor<float> qsaQNorm, qsaKNorm;
};


/*
    KeySelection:
    - which earlier positions one query may attend to. dense means all of
      them, which is every query until the context outgrows what the
      indexer is allowed to keep
*/
struct KeySelection {
    bool                  dense = true;
    std::vector<uint32_t> keys;     // sorted, when not dense
};


/* ========================================================================= //
    Trace
// ========================================================================= */

struct LocalTrace {
    std::vector<std::pair<std::string, std::vector<float>>> items;

    void add(const std::string& name, const float* data, size_t n) {
        items.emplace_back(name, std::vector<float>(data, data + n));
    }

    const std::vector<float>* find(const std::string& name) const {
        for (const auto& i : items) if (i.first == name) return &i.second;
        return nullptr;
    }
};


/* ========================================================================= //
    KV cache
// ========================================================================= */

struct LocalCache {
    // Resident Metal state is private to one conversation. Copies materialize
    // its KV history on the CPU rather than sharing a mutable GPU cache.
    std::shared_ptr<void> device;
    const void* deviceOwner = nullptr;
    size_t deviceEpoch = 0;
    bool deviceDisabled = false;
    std::vector<std::vector<float>> keys, values;

    /*
        A linear-attention layer keeps no per-token history at all. Its whole
        memory is one [keyDim, valueDim] matrix per value head, plus the last
        few inputs the causal convolution still needs. That is CONSTANT in
        sequence length, which is the entire reason the architecture exists -
        and it means these layers contribute nothing to the growth that makes
        a long context expensive.
    */
    std::vector<std::vector<float>> recurrent;   // [layer][vHead * kDim * vDim]
    std::vector<std::vector<float>> convWindow;  // [layer][(kernel-1) * convWidth]

    /*
        A latent-attention layer keeps its latents in `keys` and nothing in
        `values`. Its indexer keeps a small key and gate per token, and one
        pooled key per complete pool of them, built once when the pool fills
    */
    std::vector<std::vector<float>> indexKeys, indexGates, poolKeys;

    /*
        Qwen4's per-layer embedding hashes each position with the two before
        it, so the token ids are kept; and its dilated convolution needs the
        last (kernel - 1) * dilation of its inputs, per layer that has one.
        An attention layer with an indexer keeps each token's index key in
        indexKeys and one compressed key per complete group in poolKeys.
    */
    std::vector<size_t>             tokens;
    std::vector<std::vector<float>> pleWindow;   // [layer][(kernel-1)*dilation * S*hidden]

    /*
        The rotary position of every slot, as (time, height, width). A slot
        is where a token sits in the cache; its position is what RoPE rotates
        it by, and once an image is in the sequence the two part company:
        the image's tokens share a time position and take their row and
        column for the other two, and the text after it carries on from
        past the image's largest position rather than from its slot.
        ropeShift is that difference for the text that follows, so a token
        appended with no positions given sits at (slot + ropeShift) on all
        three axes. Kept per slot because Qwen4's indexer rotates a whole
        group's compressed key by its FIRST token's position, long after.
    */
    std::vector<int32_t>            ropePositions;  // [capacity][3]
    long long                       ropeShift = 0;

    const int32_t* ropeAt(size_t slot) const { return &ropePositions[slot * 3]; }

    size_t length = 0, capacity = 0;
    size_t releasedWidth = 0; // CPU KV storage released while the GPU owns history

    LocalCache() = default;
    LocalCache(const LocalCache& other) : keys(other.keys), values(other.values),
        recurrent(other.recurrent), convWindow(other.convWindow), indexKeys(other.indexKeys),
        indexGates(other.indexGates), poolKeys(other.poolKeys), tokens(other.tokens),
        pleWindow(other.pleWindow), ropePositions(other.ropePositions), ropeShift(other.ropeShift),
        length(other.length), capacity(other.capacity), releasedWidth(other.releasedWidth) {
        if (other.device) readDevice(other.device.get());
    }
    LocalCache& operator=(const LocalCache& other) {
        if (this != &other) *this = LocalCache(other);
        return *this;
    }
    LocalCache(LocalCache&&) = default;
    LocalCache& operator=(LocalCache&&) = default;

    void ensureHost() {
        if (!releasedWidth) return;
        for (auto& row : keys) row.resize(capacity * releasedWidth);
        for (auto& row : values) row.resize(capacity * releasedWidth);
        releasedWidth = 0;
    }
    void releaseHost(size_t width) {
        for (auto& row : keys) std::vector<float>().swap(row);
        for (auto& row : values) std::vector<float>().swap(row);
        releasedWidth = width;
    }
    void readDevice(void* source) {
        ensureHost();
        std::vector<float*> k, v;
        for (auto& row : keys) k.push_back(row.data());
        for (auto& row : values) v.push_back(row.data());
        aigpu_dense_read_cache(source, k.data(), v.data(), uint32_t(length));
    }
    void syncDevice() {
        if (device) { readDevice(device.get()); device.reset(); }
    }

    void resize(const LocalConfig& cfg, size_t maxSeq) {
        device.reset(); deviceOwner = nullptr; deviceDisabled = false;
        capacity = maxSeq;
        length = 0; releasedWidth = 0;

        keys.assign(cfg.nLayer, {});
        values.assign(cfg.nLayer, {});
        recurrent.assign(cfg.nLayer, {});
        convWindow.assign(cfg.nLayer, {});
        indexKeys.assign(cfg.nLayer, {});
        indexGates.assign(cfg.nLayer, {});
        poolKeys.assign(cfg.nLayer, {});
        pleWindow.assign(cfg.nLayer, {});
        tokens.assign(cfg.hasPLE() ? maxSeq : 0, 0);
        ropePositions.assign(maxSeq * 3, 0);
        ropeShift = 0;

        for (size_t l = 0; l < cfg.nLayer; ++l) {
            if (l < cfg.pleIndex.size() && cfg.pleIndex[l] >= 0)
                pleWindow[l].assign((cfg.pleConvKernel - 1) * cfg.ngramSize
                                    * cfg.streams() * cfg.hidden, 0.0f);
            if (cfg.mixers[l] == MixerKind::Attention && cfg.qsaHeads > 0) {
                indexKeys[l].assign(maxSeq * cfg.qsaHeadDim, 0.0f);
                poolKeys[l].assign((maxSeq / cfg.qsaCompress + 1) * cfg.qsaHeadDim, 0.0f);
            }
        }

        for (size_t l = 0; l < cfg.nLayer; ++l) {
            if (cfg.mixers[l] == MixerKind::GatedDeltaNet || cfg.mixers[l] == MixerKind::KimiDelta) {
                recurrent[l].assign(cfg.linValueHeads * cfg.linKeyDim * cfg.linValueDim, 0.0f);
                convWindow[l].assign((cfg.convKernel - 1) * cfg.linConvWidth(), 0.0f);
            } else if (cfg.mixers[l] == MixerKind::LatentAttention) {
                keys[l].assign(maxSeq * cfg.kvLoraRank, 0.0f);
                if (cfg.indexHeads > 0) {
                    indexKeys[l].assign(maxSeq * cfg.indexHeadDim, 0.0f);
                    indexGates[l].assign(maxSeq * cfg.indexHeadDim, 0.0f);
                    poolKeys[l].assign((maxSeq / cfg.indexKPool + 1) * cfg.indexHeadDim, 0.0f);
                }
            } else {
                keys[l].assign(maxSeq * cfg.kvWidth(), 0.0f);
                values[l].assign(maxSeq * cfg.kvWidth(), 0.0f);
            }
        }
    }

    void reset() {
        device.reset();
        ensureHost(); deviceOwner = nullptr; deviceDisabled = false;
        length = 0;
        ropeShift = 0;
        for (auto& r : recurrent) std::fill(r.begin(), r.end(), 0.0f);
        for (auto& c : convWindow) std::fill(c.begin(), c.end(), 0.0f);
        for (auto& p : pleWindow) std::fill(p.begin(), p.end(), 0.0f);
    }
};


/* ========================================================================= //
    Shared primitives
// ========================================================================= */

inline void rmsNormRow(const float* x, const float* w, float* out, size_t n, float eps,
                       float weightOffset = 0.0f) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += x[i] * x[i];

    const float inv = 1.0f / std::sqrt(sum / static_cast<float>(n) + eps);
    for (size_t i = 0; i < n; ++i) out[i] = x[i] * inv * (w[i] + weightOffset);
}

/*
    layerNormRow:
    - centres as well as scales, and carries a bias. The variance is the
      biased one, dividing by n rather than n-1
*/
inline void layerNormRow(const float* x, const float* w, const float* b,
                         float* out, size_t n, float eps) {
    float mean = 0.0f;
    for (size_t i = 0; i < n; ++i) mean += x[i];
    mean /= static_cast<float>(n);

    float var = 0.0f;
    for (size_t i = 0; i < n; ++i) { const float d = x[i] - mean; var += d * d; }
    var /= static_cast<float>(n);

    const float inv = 1.0f / std::sqrt(var + eps);
    for (size_t i = 0; i < n; ++i) out[i] = (x[i] - mean) * inv * w[i] + (b ? b[i] : 0.0f);
}

inline float siluOf(float x)  { return x / (1.0f + std::exp(-x)); }

inline float sigmoidOf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

/* log(1 + e^x), computed so a large x does not overflow the exponential */
inline float softplusOf(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

/* scales a vector to unit length; the delta rule normalises q and k this way
   before the recurrence so the state cannot be driven by their magnitude */
inline void l2normalise(float* v, size_t n, float eps = 1e-6f) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += v[i] * v[i];

    const float inv = 1.0f / std::sqrt(sum + eps);
    for (size_t i = 0; i < n; ++i) v[i] *= inv;
}

inline float geluTanhOf(float x) {
    const float k = 0.7978845608028654f;     // sqrt(2/pi)
    return 0.5f * x * (1.0f + std::tanh(k * (x + 0.044715f * x * x * x)));
}

/*
    ropeRow(vec, heads, headDim, position, theta, rotaryDims):
    - rotaryDims lets only the first part of each head carry position, which
      is what a partial rotary factor means. The dimensions beyond it are left
      exactly as they are rather than rotated by zero, and the pairing is
      within the rotated part, not across the whole head
*/
inline void ropeRow(float* vec, size_t heads, size_t headDim, size_t position,
                    float theta, size_t rotaryDims = 0) {
    const size_t span = (rotaryDims == 0 || rotaryDims > headDim) ? headDim : rotaryDims;
    const size_t half = span / 2;

    for (size_t j = 0; j < half; ++j) {
        const float freq =
            1.0f / std::pow(theta, static_cast<float>(2 * j) / static_cast<float>(span));
        const float angle = static_cast<float>(position) * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);

        for (size_t h = 0; h < heads; ++h) {
            float* head = vec + h * headDim;
            const float a = head[j];
            const float b = head[j + half];
            head[j]        = a * c - b * s;
            head[j + half] = b * c + a * s;
        }
    }
}


/* ========================================================================= //
    LocalModel
// ========================================================================= */

// Optional wall-clock accounting without retaining activation traces.
// A model instance, like its forward scratch/cache, is not concurrently mutable.
struct LocalProfile {
    enum Stage { Other, Attention, Delta, Latent, MLP, Output, Resident, Count };
    static const char* name(size_t stage) {
        static const char* names[]{"embedding/norm/residual", "attention", "recurrent attention",
            "latent attention/indexer", "feed forward/experts", "output norm/projection", "resident GPU"};
        return names[stage];
    }
    bool enabled = false;
    std::array<double, Count> seconds{};
    std::array<size_t, Count> calls{};
    void reset() { seconds.fill(0); calls.fill(0); }
};

/*
    LocalSplice:
    - what a forward pass takes besides token ids when some of its tokens are
      not text. An image goes into a prompt as a run of placeholder tokens,
      and each of those has its embedding REPLACED by one row the vision
      tower produced: rows[t] stands in for the embedding of token t wherever
      take[t] is set, and the id is still what the per-layer embedding hashes.
    - positions gives each token its rotary (time, height, width) position.
      Left null, a token sits at its slot plus the cache's ropeShift on all
      three axes, which for plain text is simply its slot
*/
struct LocalSplice {
    const float*   rows      = nullptr;     // [count][hidden]
    const uint8_t* take      = nullptr;     // [count]
    const int32_t* positions = nullptr;     // [count][3]
};


struct LocalModel {
    mutable LocalProfile profile;
    double arrangeSeconds = 0;
    ArchSpec                 spec;
    LocalConfig              cfg;
    quant::Type              quantType = quant::Type::None;
    ModelWeights             weights;
    Tokenizer                tokenizer;

    /*
        Whether this model's chat template uses a <think> block - read from
        tokenizer_config.json when there is one. The vocabulary is the wrong
        place to ask: Qwen ships one tokenizer across the family, so the
        token exists in a coder model that was never trained to see it, and
        handing that model an empty think block makes it end its turn on
        the spot. templateKnown says whether the answer came from the
        template or fell back to the vocabulary
    */
    bool                     templateKnown = false;
    bool                     templateThinks = false;

    Weight                   embed, lmHead;
    Tensor<float>            posEmbed;                 // learned positions only
    Tensor<float>            finalNorm, finalNormBias;
    GatedResidual            grMixer;                 // Qwen4: collapses the streams at the end
    std::vector<LocalLayer>  layers;

    std::string              modelType;
    std::string              prefix = "model.";      // or model.language_model.
    std::string              error;


    /* ===================================================================== //
        Loading
    // ===================================================================== */

    /*
        plan(directory, quantise):
        - what loading this model will cost, before a byte is allocated.
          It goes through the spec rather than straight to the weights so
          that whatever branches an architecture reads past - a speculative
          decoding head, a vision tower - are not counted against it.
    */
    /*
        randomInitialiser(seed):
        - plausible values for a model that was never trained, so that a
          topology can be run without its weights.

        Getting the scale wrong here is not subtle. Draw every matrix from
        uniform [-1, 1] and the residual stream saturates within two or three
        layers, every logit comes back NaN, and the run tells you nothing
        about the architecture - which was the only thing being tested. So
        matrices are drawn from the same normal a real initialisation uses,
        and the tensors that are not matrices get the specific values their
        reference constructors give them:

          - a norm weight has to be the IDENTITY, which is 1 normally and 0
            under the qwen3_5 convention where the model computes (1 + w)
          - A_log holds log of a decay drawn from (0.01, 16]. Zero there
            means a decay of exactly one - a linear-attention state that
            never forgets. That is degenerate rather than immediately
            explosive, and a short prompt will not show it, which is
            precisely why it is worth setting correctly rather than trusting
            a run to catch it
          - dt_bias is ones, not zeros

        Everything else one-dimensional is a bias, and zero is right for it.
    */
    WeightInitialiser randomInitialiser(uint64_t seed) const {
        const float range = cfg.initRange;
        const float identity = 1.0f - spec.normWeightOffset;

        return [range, identity, seed](const std::string& name,
                                       const TensorInfo& info, float* out) {
            const size_t n = info.numel();

            const bool isNorm = name.find("norm") != std::string::npos;
            const bool isDecay = name.find("A_log") != std::string::npos;

            if (info.shape.size() < 2 && !isDecay) {
                /* a norm's bias is still a bias, and a hyper-connection's
                   three gains start at one like the reference's do */
                const bool isBias = name.size() >= 5 && name.compare(name.size() - 5, 5, ".bias") == 0;
                const bool isGain = name.find("hc_") != std::string::npos
                                 && name.find("_scale") != std::string::npos;
                const float value = (name.find("dt_bias") != std::string::npos) ? 1.0f
                                  : isGain ? 1.0f
                                  : isBias ? 0.0f
                                  : isNorm ? identity
                                  : 0.0f;
                for (size_t i = 0; i < n; ++i) out[i] = value;
                return;
            }

            /*
                A generator per fixed-size chunk rather than one for the whole
                model. Eighty billion normals is a quarter of an hour of
                Box-Muller on one core, and chunking is what lets all of them
                run at once.

                The chunk size is a constant and every chunk's seed comes from
                the tensor's NAME, so the same --seed gives the same model
                whatever the thread count and however the checkpoint happened
                to be split into shards. Threading a generator by handing
                slices of one stream to different threads would not: the
                answer would change with the scheduler.

                Keep it well BELOW the size of the tensors being filled. An
                expert matrix here is 2048x512, which is 1<<20 exactly - so a
                chunk of 1<<20 gave every one of the 73,728 of them a single
                chunk, generated on one thread while still paying for a
                24-thread wake-up. That measured 23 minutes where it should
                have been one.
            */
            constexpr size_t CHUNK = size_t(1) << 14;
            const size_t chunks = (n + CHUNK - 1) / CHUNK;
            const uint64_t base = seed ^ stableHash(name);

            kernels::Pool::instance().run(chunks, [&](size_t begin, size_t end) {
                for (size_t c = begin; c < end; ++c) {
                    math::random::Random rng(base + c * 0x9E3779B97F4A7C15ULL);

                    const size_t from = c * CHUNK;
                    const size_t to = std::min(from + CHUNK, n);

                    if (isDecay) {
                        for (size_t i = from; i < to; ++i)
                            out[i] = std::log(static_cast<float>(rng.randDouble(0.01, 16.0)));
                    } else {
                        for (size_t i = from; i < to; ++i)
                            out[i] = static_cast<float>(rng.normal(0.0, double(range)));
                    }
                }
            });
        };
    }


    /*
        perturbInitialiser(seed, epsilon):
        - every weight offset by an independent uniform draw from
          [-epsilon, +epsilon]. The trained structure is still there; the
          question is how much of it survives being jogged.

        The offset is ABSOLUTE, not a fraction of each weight, because that
        is what makes the experiment mean one thing: every weight is
        disturbed by the same amount regardless of how large it happens to
        be, so what the run measures is the model's tolerance and not a
        rescaling of it. A weight in one of these checkpoints is typically
        around 0.02, so an epsilon of 0.001 is a perturbation of a few
        percent and 0.02 is total.

        Same chunking and the same name-derived seeds as the synthetic
        initialiser, so --seed reproduces a perturbation exactly.
    */
    WeightInitialiser perturbInitialiser(uint64_t seed, float epsilon) const {
        return [seed, epsilon](const std::string& name,
                               const TensorInfo& info, float* out) {
            const size_t n = info.numel();

            constexpr size_t CHUNK = size_t(1) << 14;
            const size_t chunks = (n + CHUNK - 1) / CHUNK;
            const uint64_t base = seed ^ stableHash(name);

            kernels::Pool::instance().run(chunks, [&](size_t begin, size_t end) {
                for (size_t c = begin; c < end; ++c) {
                    math::random::Random rng(base + c * 0x9E3779B97F4A7C15ULL);

                    const size_t from = c * CHUNK;
                    const size_t to = std::min(from + CHUNK, n);

                    for (size_t i = from; i < to; ++i)
                        out[i] += static_cast<float>(
                            rng.randDouble(-double(epsilon), double(epsilon)));
                }
            });
        };
    }


    /* FNV-1a. std::hash makes no promise about being the same twice, and a
       seed that does not reproduce the same model defeats the point */
    static uint64_t stableHash(const std::string& text) {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (unsigned char c : text) {
            h ^= c;
            h *= 0x100000001B3ULL;
        }
        return h;
    }


    static ModelWeights::Plan plan(const fs::path& directory, quant::Type quantise) {
        ModelWeights::Plan out;

        const files::json::ParseResult config =
            files::json::parseFile(directory / "config.json");
        if (!config.ok) {
            out.error = "config.json: " + config.error;
            return out;
        }

        const files::json::Value& root = config.value;
        const files::json::Value& text =
            root["text_config"].isObject() ? root["text_config"] : root;

        const ArchSpec* spec =
            specFor(root["model_type"].asString(text["model_type"].asString()));

        return ModelWeights::plan(directory, quantise,
                                  spec ? skippedPrefixes(*spec, text) : std::vector<std::string>(),
                                  spec ? spec->diskPatterns : std::vector<std::string>());
    }


    /*
        randomSeed: when set, the weights are interfered with.
        - epsilon of zero replaces them entirely: the topology, the tokenizer
          and every shape still come from the checkpoint, only the numbers
          are invented, and no payload is read at all.
        - epsilon above zero keeps the trained weights and offsets each one
          by a uniform draw from [-epsilon, +epsilon].
    */
    bool load(const fs::path& directory, const LoadProgress& onProgress = {},
              quant::Type quantise = quant::Type::None,
              const std::optional<uint64_t>& randomSeed = std::nullopt,
              float epsilon = 0.0f) {
        error.clear();

        const files::json::ParseResult config =
            files::json::parseFile(directory / "config.json");
        if (!config.ok) { error = "config.json: " + config.error; return false; }

        const files::json::Value& root = config.value;
        const files::json::Value& text =
            root["text_config"].isObject() ? root["text_config"] : root;

        modelType = root["model_type"].asString(text["model_type"].asString());
        const ArchSpec* found = specFor(modelType);
        if (!found) {
            std::string known;
            for (const ArchSpec& k : specRegistry())
                known += (known.empty() ? "" : ", ") + k.modelType;
            error = "unsupported model_type \"" + modelType + "\" (known: " + known + ")";
            return false;
        }
        spec = *found;

        if (!cfg.loadFrom(text, spec)) { error = "config.json: " + (cfg.error.empty() ? "bad or missing fields" : cfg.error); return false; }

        /* decoupled RoPE inside latent attention is the DeepSeek-V3 shape;
           GLM-5.3 has none and that is the only one written */
        if (cfg.hasLatentLayers() && cfg.qkRopeDim > 0) {
            error = "latent attention with qk_rope_head_dim > 0 is not supported";
            return false;
        }

        readStopIds(directory, root, text);

        quantType = quantise;

        /* false: bfloat16 stays as-is rather than being widened. When
           quantising, each shard is converted and released as it is read */
        /* a speculative-decoding head carries a second full bank of experts
           that the ordinary forward pass never reads; do not pay for it */
        weights.skipPrefixes = skippedPrefixes(spec, text);
        weights.diskPatterns = spec.diskPatterns;
        if (randomSeed && epsilon > 0.0f)
            weights.perturb = perturbInitialiser(*randomSeed, epsilon);
        else if (randomSeed)
            weights.synthesise = randomInitialiser(*randomSeed);

        /* synthesised and perturbed weights take their own path through the
           loader, which never offers anything to the sink */
        streamed.clear();
        streamedBytes = 0;
        weights.deviceSink = nullptr;
        if (streamToDevice && !randomSeed && gpu::available())
            prepareStream(directory, *streamToDevice);

        const bool loaded = weights.load(directory, false, onProgress, quantise);
        weights.deviceSink = nullptr;
        if (!loaded) {
            error = weights.error;
            return false;
        }

        /* what streamed has no host copy to fall back to */
        if (!streamed.empty()) hostReleased = true;
        const auto arrangeBegin = std::chrono::steady_clock::now();
        /*
            A multimodal checkpoint nests the text tower under
            model.language_model., a text-only one does not. Pick whichever
            prefix the file actually uses rather than guessing from the type
        */
        for (const std::string& candidate : spec.prefixCandidates)
            if (weights.contains(candidate + "norm.weight")) { prefix = candidate; break; }

        /* Qwen4 has no final norm to recognise the prefix by; its embedding
           table is as reliable a landmark */
        if (spec.names.finalNorm.empty())
            for (const std::string& candidate : spec.prefixCandidates)
                if (weights.contains(candidate + "embed_tokens.weight")) { prefix = candidate; break; }

        if (!loadTokenizer(directory))       { return false; }

        /*
            the per-layer fetch is where a Conv1D checkpoint materialises its
            transposes, so it can allocate too and is worth guarding as well
        */
        try {
            if (!loadTopLevel()) return false;
            if (!loadLayers())   return false;
            arrangeSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - arrangeBegin).count();
        } catch (const std::bad_alloc&) {
            error = "out of memory arranging the weights";
            return false;
        }

        return true;
    }


    /* the template is the authority on what the model expects around a
       turn; the vocabulary only says which tokens exist */
    void readChatTemplate(const fs::path& directory) {
        templateKnown = templateThinks = false;

        std::string tmpl;
        const fs::path config = directory / "tokenizer_config.json";
        if (fs::exists(config)) {
            const files::json::ParseResult parsed = files::json::parseFile(config);
            if (parsed.ok) tmpl = parsed.value["chat_template"].asString();
        }

        /* newer checkpoints keep the template in a file of its own */
        const fs::path jinja = directory / "chat_template.jinja";
        if (tmpl.empty() && fs::exists(jinja)) {
            std::ifstream in(jinja, std::ios::binary);
            tmpl.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        if (tmpl.empty()) return;

        templateKnown  = true;
        templateThinks = tmpl.find("<think>") != std::string::npos;
    }

    /*
        The ids that end a reply, as the checkpoint declares them in
        eos_token_id - a single id or a list, in config.json and again in
        generation_config.json. GLM ends its turn by starting the user's,
        on <|user|>, which no fixed list of end markers would have guessed
    */
    std::vector<size_t> stopIds;

    void readStopIds(const fs::path& directory, const files::json::Value& root,
                     const files::json::Value& text) {
        stopIds.clear();

        const auto add = [&](const files::json::Value& v) {
            if (v.isNumber()) stopIds.push_back(v.asSize());
            for (size_t i = 0; v.isArray() && i < v.size(); ++i)
                if (v[i].isNumber()) stopIds.push_back(v[i].asSize());
        };

        add(root["eos_token_id"]);
        add(text["eos_token_id"]);

        const fs::path generation = directory / "generation_config.json";
        if (fs::exists(generation)) {
            const files::json::ParseResult parsed = files::json::parseFile(generation);
            if (parsed.ok) add(parsed.value["eos_token_id"]);
        }
    }

    /* true if a think block belongs in the assistant turn */
    bool usesThinkBlock() const {
        return templateKnown ? templateThinks : tokenizer.hasSpecial("<think>");
    }

    bool loadTokenizer(const fs::path& directory) {
        readChatTemplate(directory);

        if (fs::exists(directory / "tokenizer.json")) {
            if (tokenizer.loadJson(directory / "tokenizer.json")) return true;
            error = "tokenizer.json: " + tokenizer.error;
            return false;
        }

        if (fs::exists(directory / "vocab.json") && fs::exists(directory / "merges.txt")) {
            if (tokenizer.load(directory / "vocab.json", directory / "merges.txt")) return true;
            error = "vocab.json/merges.txt: " + tokenizer.error;
            return false;
        }

        /* Qwen4 ships tiktoken's file at the top and keeps a tokenizer.json
           for everything else in a compatibility folder: same vocabulary */
        if (fs::exists(directory / "tokenizer-compat" / "tokenizer.json")) {
            if (tokenizer.loadJson(directory / "tokenizer-compat" / "tokenizer.json")) return true;
            error = "tokenizer-compat/tokenizer.json: " + tokenizer.error;
            return false;
        }

        error = "no tokenizer.json or vocab.json+merges.txt in " + directory.string();
        return false;
    }


    /* ===================================================================== //
        Streaming to the device

        With streamToDevice set, load() sends each chosen matrix to the GPU
        the moment it has been read (and quantised), and drops the host
        copy there and then. System memory never holds more than the tensor
        in flight plus what stays on the CPU anyway - norms, the embedding
        table, anything over the VRAM budget.

        The alternative, and what toDevice() alone does, is to build the
        whole model in RAM and copy it across afterwards: a 16 GB model on
        a machine with 32 GB of RAM pages everything else out to load
        weights that will not live in RAM at all.

        toDevice() still runs afterwards and finishes the job - the fused
        qkv/gate_up slices, float routers, whatever was not streamed - with
        the budget that is left.
    // ===================================================================== */

    struct StreamedWeight {
        gpu::BufferRef dev, scales;
        DevDType       type = DevDType::None;
        size_t         outDim = 0, inDim = 0;

        Weight weight() const {
            Weight w;
            w.dev = dev; w.devScales = scales; w.devType = type;
            w.outDim = outDim; w.inDim = inDim;
            return w;
        }
    };

    std::unordered_map<std::string, StreamedWeight> streamed;
    size_t streamedBytes = 0;

    /* set before load() to stream; the plan's budget and reserve apply */
    std::optional<OffloadPlan> streamToDevice;

    struct StreamChoice {
        std::unordered_set<std::string> names;
        size_t bytes = 0;
    };

    /*
        templateMatch(name, tmpl, layer):
        - name against a NameMap template, {L} and {E} each matching one or
          more digits; the {L} digits come back as the layer
    */
    static bool templateMatch(const std::string& name, const std::string& tmpl, long& layer) {
        size_t n = 0, t = 0;
        while (t < tmpl.size()) {
            if (tmpl.compare(t, 3, "{L}") == 0 || tmpl.compare(t, 3, "{E}") == 0) {
                const bool isLayer = tmpl[t + 1] == 'L';
                const size_t begin = n;
                while (n < name.size() && name[n] >= '0' && name[n] <= '9') ++n;
                if (n == begin) return false;
                if (isLayer) layer = std::stol(name.substr(begin, n - begin));
                t += 3;
                continue;
            }
            if (n >= name.size() || name[n] != tmpl[t]) return false;
            ++n; ++t;
        }
        return n == name.size();
    }

    /*
        chooseStreamed(directory, spec, quantise, skip, disk, budget):
        - from the headers alone, which matrices go to the GPU while
          loading. Read nothing but the headers, so it doubles as the
          estimate of how much system memory a GPU load will need.

        Only the matrices the forward pass touches through apply() alone
        are candidates: every per-layer projection fetch() hands straight
        to a Weight. Not the embedding table (rows are gathered on the
        host), not the fused qkv or gate_up (sliced into views on the
        host), not kv_b_proj (widened to floats). A candidate must also be
        in a form the kernels take: quantised codes, or bfloat16 when not
        quantising.

        Whole layers go or do not go, in order, exactly as toDevice() does
        it - and that matters more than tidiness here: a mixture-of-experts
        layer takes its fused CPU path only when NO expert is on the
        device, so a layer must never be split between the two.
    */
    static StreamChoice chooseStreamed(const fs::path& directory, const ArchSpec& spec,
                                       quant::Type quantise,
                                       const std::vector<std::string>& skip,
                                       const std::vector<std::string>& disk,
                                       size_t budget) {
        StreamChoice out;
        if (spec.layout != LinearLayout::OutIn) return out;    // GPT-2 transposes at fetch

        const NameMap& m = spec.names;
        const std::string* perLayer[] = {
            &m.q, &m.k, &m.v, &m.o, &m.gate, &m.up, &m.down,
            &m.router, &m.expertGate, &m.expertUp, &m.expertDown,
            &m.sharedGate, &m.sharedUp, &m.sharedDown, &m.sharedScale,
            &m.linQKV, &m.linA, &m.linB, &m.linZ, &m.linOut,
            &m.linQ, &m.linK, &m.linV, &m.linFA, &m.linFB, &m.linGA, &m.linGB,
            &m.mlaQA, &m.mlaQB, &m.mlaKVA,
            &m.idxQB, &m.idxK, &m.idxWeights, &m.idxGate,
            &m.hcAttnFn, &m.hcFfnFn,
            &m.grAttnDown, &m.grAttnUp, &m.grAttnInject,
            &m.grFfnDown, &m.grFfnUp, &m.grFfnInject,
            &m.pleKey, &m.pleValue, &m.qsaQK,
        };

        std::vector<std::string> prefixes = spec.prefixCandidates;
        prefixes.push_back("model.");

        /* the layer a candidate belongs to, -1 for the untied lm_head, or
           nothing when it is not a candidate at all */
        const auto layerOf = [&](const std::string& name) -> std::optional<long> {
            if (!m.lmHead.empty() && name == m.lmHead && m.lmHead != m.embed) return -1;
            for (const std::string* tmpl : perLayer) {
                if (tmpl->empty() || tmpl->find("{L}") == std::string::npos) continue;
                for (const std::string& p : prefixes) {
                    long layer = -1;
                    if (templateMatch(name, applyPrefix(*tmpl, p), layer)) return layer;
                }
            }
            return std::nullopt;
        };

        std::map<long, size_t> cost;                            // by layer, -1 first
        std::vector<std::pair<std::string, long>> candidates;

        for (const std::string& file : ModelWeights::shardFiles(directory)) {
            Safetensors shard;
            if (!shard.loadHeader(directory / file)) return {};

            for (const auto& e : shard.entries) {
                const std::string& name = e.first;
                const TensorInfo& info  = e.second;

                bool ignored = false;
                for (const std::string& p : skip) if (name.compare(0, p.size(), p) == 0) ignored = true;
                for (const std::string& p : disk) if (name.find(p) != std::string::npos) ignored = true;
                if (ignored) continue;

                /* FP8 left as FP8 aliases the file; streaming has no form for it */
                if (quantise == quant::Type::None && info.dtype == "F8_E4M3") return {};

                const std::optional<long> layer = layerOf(name);
                if (!layer) continue;

                size_t bytes = 0;
                if (quantise != quant::Type::None) {
                    if (!ModelWeights::worthQuantizing(name, info)) continue;
                    quant::QuantTensor shape;
                    shape.type   = ModelWeights::typeFor(name, quantise);
                    shape.outDim = info.shape[0];
                    shape.inDim  = info.shape[1];
                    bytes = shape.byteCount();
                } else {
                    if (info.dtype != "BF16" || info.shape.size() != 2) continue;
                    bytes = info.byteCount();
                }

                cost[*layer] += bytes;
                candidates.emplace_back(name, *layer);
            }
        }

        std::unordered_set<long> chosen;
        for (const auto& [layer, bytes] : cost) {
            if (bytes > budget) {
                if (layer == -1) continue;      // the head alone; layers may still fit
                break;                          // stop at the first layer that will not
            }
            budget -= bytes;
            out.bytes += bytes;
            chosen.insert(layer);
        }

        for (const auto& [name, layer] : candidates)
            if (chosen.count(layer)) out.names.insert(name);
        return out;
    }

    /* the VRAM a plan allows: its explicit budget, or what is free less the
       reserve. aigpu_free_memory already stops at an iGPU's carve-out */
    static size_t deviceBudget(const OffloadPlan& plan) {
        if (plan.vramBudget) return plan.vramBudget;
        const size_t free = gpu::freeMemory();
        return free > plan.reserve ? free - plan.reserve : 0;
    }

    /*
        streamEstimate(directory, quantise, plan):
        - the bytes a GPU load would send across while reading, which are
          bytes the host then never holds. For the memory check before a
          load: the peak in system memory is the CPU-side peak less this
    */
    static size_t streamEstimate(const fs::path& directory, quant::Type quantise,
                                 const OffloadPlan& plan = {}) {
        if (!gpu::available()) return 0;

        const files::json::ParseResult config = files::json::parseFile(directory / "config.json");
        if (!config.ok) return 0;
        const files::json::Value& root = config.value;
        const files::json::Value& text = root["text_config"].isObject() ? root["text_config"] : root;
        const ArchSpec* spec = specFor(root["model_type"].asString(text["model_type"].asString()));
        if (!spec) return 0;

        return chooseStreamed(directory, *spec, quantise, skippedPrefixes(*spec, text),
                              spec->diskPatterns, deviceBudget(plan)).bytes;
    }

    /*
        prepareStream(directory, plan):
        - installs the sink on `weights`. An upload that fails declines the
          matrix rather than failing the load - the host keeps it and it
          runs on the CPU - and declines everything after it. The layer it
          happened in can then be split, which the forward pass tolerates:
          apply() dispatches per weight, and the fused expert path checks
          every expert rather than the first
    */
    void prepareStream(const fs::path& directory, const OffloadPlan& plan) {
        StreamChoice choice = chooseStreamed(directory, spec, quantType, weights.skipPrefixes,
                                             weights.diskPatterns, deviceBudget(plan));
        if (choice.names.empty()) return;

        auto refused = std::make_shared<bool>(false);
        weights.deviceSink = [this, names = std::move(choice.names), refused]
                             (const ModelWeights::DeviceOffer& offer) {
            if (*refused || !names.count(offer.name)) return false;

            StreamedWeight s;
            size_t bytes = 0;
            if (offer.quantised) {
                const quant::QuantTensor& q = *offer.quantised;
                const size_t codeBytes  = q.outDim * q.rowBytes();
                const size_t scaleBytes = q.outDim * q.blocksPerRow() * sizeof(float);
                s.dev    = gpu::upload(q.quants.get(), codeBytes);
                s.scales = s.dev ? gpu::upload(q.scales.get(), scaleBytes) : nullptr;
                switch (q.type) {
                    case quant::Type::Q4: s.type = DevDType::Q4; break;
                    case quant::Type::Q3: s.type = DevDType::Q3; break;
                    case quant::Type::Q2: s.type = DevDType::Q2; break;
                    default:              s.type = DevDType::Q8; break;
                }
                s.outDim = q.outDim; s.inDim = q.inDim;
                bytes = codeBytes + scaleBytes;
                if (!s.scales) s.dev = nullptr;
            } else if (offer.bf16) {
                bytes    = offer.info.byteCount();
                s.dev    = gpu::upload(offer.bf16, bytes);
                s.type   = DevDType::BF16;
                s.outDim = offer.info.shape[0];
                s.inDim  = offer.info.shape[1];
            }

            if (!s.dev) { *refused = true; return false; }

            streamed.emplace(offer.name, std::move(s));
            streamedBytes += bytes;
            return true;
        };
    }


    /*
        fetch(name):
        - a matrix in whichever dtype it was stored, with the Conv1D layouts
          already transposed into [out, in]. Everything downstream sees one
          orientation
    */
    std::string named(const std::string& tmpl, size_t layer) const {
        return applyPrefix(expandName(tmpl, layer), prefix);
    }
    std::string named(const std::string& tmpl) const {
        return applyPrefix(tmpl, prefix);
    }
    std::string named(const std::string& tmpl, size_t layer, size_t expert) const {
        return applyPrefix(expandExpert(expandName(tmpl, layer), expert), prefix);
    }

    Weight fetch(const std::string& name) const {
        Weight w;
        if (name.empty() || !weights.contains(name)) return w;

        /* went to the GPU as it was read; the host never held it */
        if (const auto it = streamed.find(name); it != streamed.end()) return it->second.weight();

        /* FP8 kept as codes: [out, in] like every Linear, scales attached */
        quant::Fp8Tensor f8 = weights.fp8Tensor(name);
        if (f8.valid()) {
            w.f8 = f8;
            w.outDim = f8.outDim;
            w.inDim = f8.inDim;
            return w;
        }

        /* a quantised matrix is already [out, in] and never needs the Conv1D
           transpose: only GPT-2 uses that layout and it is not quantised */
        quant::QuantTensor q = weights.quantTensor(name);
        if (q.valid()) {
            w.q = q;
            w.outDim = q.outDim;
            w.inDim = q.inDim;
            return w;
        }

        Tensor<uint16_t> raw = weights.rawBF16(name);
        if (raw.storage) {
            w.bf16 = (spec.layout == LinearLayout::InOut) ? transposed(raw) : raw;
        } else {
            Tensor<float> f = weights.tensor(name);
            if (!f.storage) return w;
            w.f32 = (spec.layout == LinearLayout::InOut) ? transposed(f) : f;
        }

        const std::vector<size_t>& shape = w.isBF16() ? w.bf16.shape : w.f32.shape;
        if (shape.size() == 2) { w.outDim = shape[0]; w.inDim = shape[1]; }
        return w;
    }

    /*
        transposed(t):
        - materialises the transpose of a 2-D weight. Only GPT-2 needs it, and
          only once at load, which is why the hot path can assume one layout
          rather than branching per matmul
    */
    template <typename T>
    static Tensor<T> transposed(const Tensor<T>& t) {
        Tensor<T> out({t.shape[1], t.shape[0]});
        const size_t rows = t.shape[0], cols = t.shape[1];
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j)
                out.ptr[j * rows + i] = t.ptr[i * cols + j];
        return out;
    }

    Tensor<float> fetchVector(const std::string& name) const {
        if (name.empty() || !weights.contains(name)) return Tensor<float>();
        return weights.tensor(name);
    }

    /* fetchDense(name): a matrix as plain [out, in] floats, whatever it was
       stored as, for the few that are read some way other than a matmul */
    Tensor<float> fetchDense(const std::string& name) const {
        const Weight w = fetch(name);
        if (!w.hasHost() || w.outDim == 0) return Tensor<float>();
        if (w.f32.storage) return w.f32.contiguous();

        Tensor<float> out = Tensor<float>::uninitialized({w.outDim, w.inDim});
        kernels::Pool::instance().run(w.outDim, [&](size_t begin, size_t end) {
            for (size_t r = begin; r < end; ++r) widenRow(w, r, out.ptr + r * w.inDim, w.inDim);
        });
        return out;
    }

    /* rowSlice(w, begin, end): rows of an [out,in] matrix as a view, which is
       how a fused qkv or gate_up is taken apart without copying */
    static Weight rowSlice(const Weight& w, size_t begin, size_t end) {
        Weight out;
        if (w.isBF16()) out.bf16 = w.bf16.slice(0, begin, end);
        else            out.f32  = w.f32.slice(0, begin, end);
        out.outDim = end - begin;
        out.inDim  = w.inDim;
        return out;
    }

    static Tensor<float> vectorSlice(const Tensor<float>& t, size_t begin, size_t end) {
        if (!t.storage) return Tensor<float>();
        return t.slice(0, begin, end).contiguous();
    }


    bool loadTopLevel() {
        embed = fetchEmbedding(named(spec.names.embed));
        if (!embed.valid()) { error = "missing " + named(spec.names.embed); return false; }

        finalNorm     = fetchVector(named(spec.names.finalNorm));
        finalNormBias = fetchVector(named(spec.names.finalNormBias));
        if (!finalNorm.storage && !spec.names.finalNorm.empty()) {
            error = "missing " + named(spec.names.finalNorm);
            return false;
        }

        /* Qwen4 ends with a gated residual that only collapses, in place of
           the final norm it does not have */
        if (cfg.hcRank > 0) {
            grMixer.norm = fetchVector(named(spec.names.grMixNorm));
            grMixer.down = fetch(named(spec.names.grMixDown));
            grMixer.up   = fetch(named(spec.names.grMixUp));
            if (!gatedResidualOk(grMixer, false)) {
                error = "missing or misshapen " + named(spec.names.grMixNorm) + " and its projections";
                return false;
            }
        }

        if (spec.pos == PosKind::Learned) {
            posEmbed = fetchVector(named(spec.names.posEmbed));
            if (!posEmbed.storage) { error = "missing " + named(spec.names.posEmbed); return false; }
        }

        lmHead = (!spec.names.lmHead.empty() && weights.contains(spec.names.lmHead))
               ? fetchEmbedding(spec.names.lmHead)
               : embed;                      // tied

        return true;
    }

    /* the embedding table is [vocab, hidden] in both conventions, so it is
       never transposed even when the model's Linear layers are */
    Weight fetchEmbedding(const std::string& name) const {
        Weight w;
        if (name.empty() || !weights.contains(name)) return w;

        /* only ever an untied lm_head: the table itself is never streamed,
           since every token gathers rows of it on the host */
        if (const auto it = streamed.find(name); it != streamed.end()) return it->second.weight();

        quant::Fp8Tensor f8 = weights.fp8Tensor(name);
        if (f8.valid()) {
            w.f8 = f8;
            w.outDim = f8.outDim;
            w.inDim = f8.inDim;
            return w;
        }

        quant::QuantTensor q = weights.quantTensor(name);
        if (q.valid()) {
            w.q = q;
            w.outDim = q.outDim;
            w.inDim = q.inDim;
            return w;
        }

        Tensor<uint16_t> raw = weights.rawBF16(name);
        if (raw.storage) w.bf16 = raw;
        else             w.f32  = weights.tensor(name);

        const std::vector<size_t>& shape = w.isBF16() ? w.bf16.shape : w.f32.shape;
        if (shape.size() == 2) { w.outDim = shape[0]; w.inDim = shape[1]; }
        return w;
    }


    bool loadLayers() {
        layers.resize(cfg.nLayer);

        for (size_t i = 0; i < cfg.nLayer; ++i) {
            LocalLayer& L = layers[i];

            L.mixer = cfg.mixers.empty() ? MixerKind::Attention : cfg.mixers[i];

            L.inputNorm        = fetchVector(named(spec.names.inputNorm, i));
            L.inputNormBias    = fetchVector(named(spec.names.inputNormBias, i));
            L.postAttnNorm     = fetchVector(named(spec.names.postAttnNorm, i));
            L.postAttnNormBias = fetchVector(named(spec.names.postAttnNormBias, i));

            /* ---- Qwen4: gated residuals, and the per-layer embedding ------ */
            if (cfg.hcRank > 0) {
                L.grAttn.norm   = fetchVector(named(spec.names.grAttnNorm, i));
                L.grAttn.down   = fetch(named(spec.names.grAttnDown, i));
                L.grAttn.up     = fetch(named(spec.names.grAttnUp, i));
                L.grAttn.inject = fetch(named(spec.names.grAttnInject, i));
                L.grFfn.norm    = fetchVector(named(spec.names.grFfnNorm, i));
                L.grFfn.down    = fetch(named(spec.names.grFfnDown, i));
                L.grFfn.up      = fetch(named(spec.names.grFfnUp, i));
                L.grFfn.inject  = fetch(named(spec.names.grFfnInject, i));
                if (!gatedResidualOk(L.grAttn, true) || !gatedResidualOk(L.grFfn, true)) {
                    error = "missing or misshapen gated-residual weights for layer " + std::to_string(i);
                    return false;
                }
            }
            if (i < cfg.pleIndex.size() && cfg.pleIndex[i] >= 0 && !loadPerLayerEmbedding(L, i))
                return false;

            /* ---- hyper-connections, in front of both halves of the layer -- */
            if (cfg.streams() > 1 && cfg.hcRank == 0) {
                L.hcAttn.fn    = fetch(named(spec.names.hcAttnFn, i));
                L.hcAttn.base  = fetchVector(named(spec.names.hcAttnBase, i));
                L.hcAttn.scale = fetchVector(named(spec.names.hcAttnScale, i));
                L.hcFfn.fn     = fetch(named(spec.names.hcFfnFn, i));
                L.hcFfn.base   = fetchVector(named(spec.names.hcFfnBase, i));
                L.hcFfn.scale  = fetchVector(named(spec.names.hcFfnScale, i));

                const size_t S = cfg.streams(), width = (2 + S) * S;
                for (const HyperConnection* hc : {&L.hcAttn, &L.hcFfn})
                    if (!hc->fn.valid() || hc->fn.outDim != width || hc->fn.inDim != S * cfg.hidden
                        || !hc->base.storage || hc->base.numel() != width
                        || !hc->scale.storage || hc->scale.numel() != 3) {
                        error = "missing or misshapen hyper-connection weights for layer "
                              + std::to_string(i);
                        return false;
                    }
            }

            /* ---- Kimi Delta Attention ------------------------------------ */
            if (L.mixer == MixerKind::KimiDelta) {
                L.linQ      = fetch(named(spec.names.linQ, i));
                L.linK      = fetch(named(spec.names.linK, i));
                L.linV      = fetch(named(spec.names.linV, i));
                L.linFA     = fetch(named(spec.names.linFA, i));
                L.linFB     = fetch(named(spec.names.linFB, i));
                L.linGA     = fetch(named(spec.names.linGA, i));
                L.linGB     = fetch(named(spec.names.linGB, i));
                L.linB      = fetch(named(spec.names.linB, i));
                L.linOut    = fetch(named(spec.names.linOut, i));
                L.linALog   = fetchVector(named(spec.names.linALog, i));
                L.linDtBias = fetchVector(named(spec.names.linDtBias, i));
                L.linNorm   = fetchVector(named(spec.names.linNorm, i));

                /* three [width, 1, kernel] kernels stacked into the one
                   [3 * width, kernel] the shared convolution code expects */
                const Tensor<float> cq = fetchVector(named(spec.names.linConvQ, i));
                const Tensor<float> ck = fetchVector(named(spec.names.linConvK, i));
                const Tensor<float> cv = fetchVector(named(spec.names.linConvV, i));
                const size_t each = cfg.linKeyWidth() * cfg.convKernel;

                const bool ok = L.linQ.valid() && L.linK.valid() && L.linV.valid()
                    && L.linFA.valid() && L.linFB.valid() && L.linGA.valid() && L.linGB.valid()
                    && L.linB.valid() && L.linOut.valid()
                    && L.linALog.storage && L.linDtBias.storage && L.linNorm.storage
                    && cq.storage && ck.storage && cv.storage
                    && cq.numel() == each && ck.numel() == each && cv.numel() == each
                    && L.linDtBias.numel() == cfg.linKeyWidth()
                    && L.linALog.numel() == cfg.linKeyHeads;
                if (!ok) {
                    error = "missing or misshapen linear-attention weights for layer "
                          + std::to_string(i);
                    return false;
                }

                L.linConv = Tensor<float>({3 * cfg.linKeyWidth(), cfg.convKernel});
                const Tensor<float> parts[] = {cq.contiguous(), ck.contiguous(), cv.contiguous()};
                for (size_t p = 0; p < 3; ++p)
                    std::copy(parts[p].ptr, parts[p].ptr + each, L.linConv.ptr + p * each);

                if (!loadFeedForward(L, i)) return false;
                continue;
            }

            /* ---- multi-head latent attention ----------------------------- */
            if (L.mixer == MixerKind::LatentAttention) {
                L.mlaQA      = fetch(named(spec.names.mlaQA, i));
                L.mlaQB      = fetch(named(spec.names.mlaQB, i));
                L.mlaKVA     = fetch(named(spec.names.mlaKVA, i));
                L.mlaQANorm  = fetchVector(named(spec.names.mlaQANorm, i));
                L.mlaKVANorm = fetchVector(named(spec.names.mlaKVANorm, i));
                L.mlaKVB     = fetchDense(named(spec.names.mlaKVB, i));
                L.o          = fetch(named(spec.names.o, i));

                const size_t rows = cfg.nHead * (cfg.qkNopeDim + cfg.vHeadDim);
                const bool ok = L.mlaQA.valid() && L.mlaQB.valid() && L.mlaKVA.valid()
                    && L.mlaQANorm.storage && L.mlaKVANorm.storage && L.o.valid()
                    && L.mlaKVB.storage && L.mlaKVB.shape.size() == 2
                    && L.mlaKVB.shape[0] == rows && L.mlaKVB.shape[1] == cfg.kvLoraRank
                    && L.mlaQB.outDim == cfg.nHead * cfg.qkNopeDim
                    && L.mlaKVA.outDim == cfg.kvLoraRank;
                if (!ok) {
                    error = "missing or misshapen latent-attention weights for layer "
                          + std::to_string(i);
                    return false;
                }

                /* a layer either runs its own indexer or borrows the last
                   one's choice; the first latent layer must be a full one */
                if (cfg.indexHeads > 0 && !cfg.indexShared[i]) {
                    L.idxQB        = fetch(named(spec.names.idxQB, i));
                    L.idxK         = fetch(named(spec.names.idxK, i));
                    L.idxWeights   = fetch(named(spec.names.idxWeights, i));
                    L.idxGate      = fetch(named(spec.names.idxGate, i));
                    L.idxKNorm     = fetchVector(named(spec.names.idxKNorm, i));
                    L.idxKNormBias = fetchVector(named(spec.names.idxKNormBias, i));
                    L.idxApe       = fetchVector(named(spec.names.idxApe, i));

                    if (!L.idxQB.valid() || !L.idxK.valid() || !L.idxWeights.valid()
                        || !L.idxGate.valid() || !L.idxKNorm.storage || !L.idxApe.storage
                        || L.idxApe.numel() != cfg.indexKPool * cfg.indexHeadDim) {
                        error = "missing or misshapen indexer weights for layer "
                              + std::to_string(i);
                        return false;
                    }
                }

                if (!loadFeedForward(L, i)) return false;
                continue;
            }

            /* ---- Gated DeltaNet layers take an entirely different set ---- */
            if (L.mixer == MixerKind::GatedDeltaNet) {
                L.linQKV    = fetch(named(spec.names.linQKV, i));
                L.linA      = fetch(named(spec.names.linA, i));
                L.linB      = fetch(named(spec.names.linB, i));
                L.linZ      = fetch(named(spec.names.linZ, i));
                L.linOut    = fetch(named(spec.names.linOut, i));
                L.linConv   = fetchVector(named(spec.names.linConv, i));
                L.linALog   = fetchVector(named(spec.names.linALog, i));
                L.linDtBias = fetchVector(named(spec.names.linDtBias, i));
                L.linNorm   = fetchVector(named(spec.names.linNorm, i));

                if (!L.linQKV.valid() || !L.linOut.valid() || !L.linConv.storage
                    || !L.linALog.storage || !L.linDtBias.storage || !L.linNorm.storage) {
                    error = "missing linear-attention weights for layer " + std::to_string(i);
                    return false;
                }

                if (!loadFeedForward(L, i)) return false;
                continue;
            }

            if (spec.qkNorm) {
                L.qNorm = fetchVector(named(spec.names.qNorm, i));
                L.kNorm = fetchVector(named(spec.names.kNorm, i));
            }

            /* Qwen4's indexer: one projection giving every index head's query
               and the single shared index key, and a norm for each */
            if (cfg.qsaHeads > 0 && L.mixer == MixerKind::Attention) {
                L.qsaQK    = fetch(named(spec.names.qsaQK, i));
                L.qsaQNorm = fetchVector(named(spec.names.qsaQNorm, i));
                L.qsaKNorm = fetchVector(named(spec.names.qsaKNorm, i));
                if (!L.qsaQK.valid() || L.qsaQK.outDim != (cfg.qsaHeads + 1) * cfg.qsaHeadDim
                    || L.qsaQK.inDim != cfg.hidden
                    || !L.qsaQNorm.storage || L.qsaQNorm.numel() != cfg.qsaHeadDim
                    || !L.qsaKNorm.storage || L.qsaKNorm.numel() != cfg.qsaHeadDim) {
                    error = "missing or misshapen indexer weights for layer " + std::to_string(i);
                    return false;
                }
            }

            /* ---- attention projections --------------------------------- */
            if (!spec.names.qkv.empty()) {
                // one matrix holding q, k and v stacked in that order
                Weight fused = fetch(named(spec.names.qkv, i));
                if (!fused.valid()) { error = "missing " + named(spec.names.qkv, i); return false; }

                const size_t qw = cfg.qWidth(), kw = cfg.kvWidth();
                L.q = rowSlice(fused, 0,           qw);
                L.k = rowSlice(fused, qw,          qw + kw);
                L.v = rowSlice(fused, qw + kw,     qw + 2 * kw);

                Tensor<float> bias = fetchVector(named(spec.names.qkvBias, i));
                if (bias.storage) {
                    L.q.bias = vectorSlice(bias, 0,       qw);
                    L.k.bias = vectorSlice(bias, qw,      qw + kw);
                    L.v.bias = vectorSlice(bias, qw + kw, qw + 2 * kw);
                }
            } else {
                L.q = fetch(named(spec.names.q, i));
                L.k = fetch(named(spec.names.k, i));
                L.v = fetch(named(spec.names.v, i));
                L.q.bias = fetchVector(named(spec.names.qBias, i));
                L.k.bias = fetchVector(named(spec.names.kBias, i));
                L.v.bias = fetchVector(named(spec.names.vBias, i));
            }

            L.o = fetch(named(spec.names.o, i));
            L.o.bias = fetchVector(named(spec.names.oBias, i));

            if (!loadFeedForward(L, i)) return false;

            if (!L.q.valid() || !L.o.valid()) {
                error = "missing weights for layer " + std::to_string(i);
                return false;
            }
        }

        return true;
    }


    /* a gated residual's four pieces, at the shapes the config implies */
    bool gatedResidualOk(const GatedResidual& g, bool withInject) const {
        const size_t S = cfg.streams(), W = S * cfg.hidden;
        if (!g.norm.storage || g.norm.numel() != W) return false;
        if (!g.down.valid() || g.down.outDim != cfg.hcRank || g.down.inDim != W) return false;
        if (!g.up.valid() || g.up.outDim != W || g.up.inDim != cfg.hcRank) return false;
        if (withInject && (!g.inject.valid() || g.inject.outDim != S || g.inject.inDim != W))
            return false;
        return true;
    }

    /*
        loadPerLayerEmbedding(L, i):
        - the table, found shard by shard in row order (or whole), and the
          hashing constants, derived from the config the way the reference
          derives them: an odd multiplier per n-gram position from splitmix64,
          and per hash head a prime table size - the (g+1)th prime from
          ngram_vocab_size_base, g counting heads across every PLE layer -
          with each head's rows following the last's
    */
    static uint64_t splitmix64(uint64_t v) {
        v += 0x9E3779B97F4A7C15ull;
        v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
        v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
        return v ^ (v >> 31);
    }

    static bool isPrime(uint64_t v) {
        if (v < 2) return false;
        if (v % 2 == 0) return v == 2;
        for (uint64_t d = 3; d * d <= v; d += 2) if (v % d == 0) return false;
        return true;
    }

    bool loadPerLayerEmbedding(LocalLayer& L, size_t i) {
        auto P = std::make_shared<PerLayerEmbedding>();
        const size_t S = cfg.streams(), W = S * cfg.hidden;
        const std::string where = " for the per-layer embedding of layer " + std::to_string(i);

        for (size_t k = 0;; ++k) {
            const ModelWeights::DiskTensor* d = weights.diskTensor(named(spec.names.pleShard, i, k));
            if (!d) break;
            P->tables.push_back(*d);
        }
        if (P->tables.empty())
            if (const ModelWeights::DiskTensor* d = weights.diskTensor(named(spec.names.pleTable, i)))
                P->tables.push_back(*d);
        if (P->tables.empty()) { error = "missing n-gram table" + where; return false; }

        P->rowsPerShard = P->tables[0].info.shape.size() == 2 ? P->tables[0].info.shape[0] : 0;
        P->headDim      = P->tables[0].info.shape.size() == 2 ? P->tables[0].info.shape[1] : 0;
        const std::string dtype = P->tables[0].info.dtype;
        for (const ModelWeights::DiskTensor& t : P->tables)
            if (t.info.shape.size() != 2 || t.info.shape[1] != P->headDim || t.info.dtype != dtype
                || (dtype != "BF16" && dtype != "F32" && dtype != "F8_E4M3")) {
                error = "n-gram table shards disagree in shape or type" + where;
                return false;
            }
        /*
            An FP8 table - the shards together - carries ONE scale, stored
            beside them as ngram_embedding.weight_scale (or _scale_inv, as
            the block-scaled matrices name theirs; both multiply). Checked
            against the bfloat16 release of the same model: codes times this
            scale give its rows to FP8 precision
        */
        if (dtype == "F8_E4M3") {
            const std::string base = named(spec.names.pleTable, i);
            const ModelWeights::DiskTensor* s = weights.diskTensor(base + "_scale");
            if (!s) s = weights.diskTensor(base + "_scale_inv");
            float scale = 0.0f;
            if (!s || s->info.numel() != 1 || !weights.readRow(*s, 0, &scale) || !std::isfinite(scale) || scale <= 0) {
                error = "FP8 n-gram table without a usable weight_scale" + where;
                return false;
            }
            for (ModelWeights::DiskTensor& t : P->tables) t.scale = scale;
        }

        if (P->headDim * cfg.ngramHeads() != cfg.pleDim) {
            error = "n-gram rows are " + std::to_string(P->headDim) + " wide, expected "
                  + std::to_string(cfg.pleDim / cfg.ngramHeads()) + where;
            return false;
        }

        P->key       = fetch(named(spec.names.pleKey, i));
        P->value     = fetch(named(spec.names.pleValue, i));
        P->normKey   = fetchVector(named(spec.names.pleNormKey, i));
        P->normQuery = fetchVector(named(spec.names.pleNormQuery, i));
        P->normConv  = fetchVector(named(spec.names.pleNormConv, i));
        P->conv      = fetchVector(named(spec.names.pleConv, i));
        if (!P->key.valid() || P->key.outDim != W || P->key.inDim != cfg.pleDim
            || !P->value.valid() || P->value.outDim != cfg.hidden || P->value.inDim != cfg.pleDim
            || !P->normKey.storage || P->normKey.numel() != W
            || !P->normQuery.storage || P->normQuery.numel() != W
            || !P->normConv.storage || P->normConv.numel() != W
            || !P->conv.storage || P->conv.numel() != W * cfg.pleConvKernel) {
            error = "missing or misshapen projections" + where;
            return false;
        }

        const uint64_t index = static_cast<uint64_t>(cfg.pleIndex[i]);
        const uint64_t maxLong = (uint64_t(1) << 63) - 1;
        const uint64_t half = std::max<uint64_t>(1, (maxLong / std::max<uint64_t>(cfg.vocab, 1)) / 2);
        const uint64_t seed = cfg.ngramSeed + 10007ull * index;
        for (size_t j = 0; j < cfg.ngramSize; ++j)
            P->multipliers.push_back(2 * (splitmix64(seed + 0x9E3779B97F4A7C15ull * (j + 1)) % half) + 1);

        const size_t heads = cfg.ngramHeads();
        uint64_t prime = cfg.ngramVocabBase - 1, total = 0;
        for (size_t g = 0; g < (index + 1) * heads; ++g) {
            do { ++prime; } while (!isPrime(prime));
            if (g >= index * heads) {
                P->sizes.push_back(prime);
                P->offsets.push_back(total);
                total += prime;
            }
        }
        if (total > P->rowsPerShard * P->tables.size()) {
            error = "n-gram table has " + std::to_string(P->rowsPerShard * P->tables.size())
                  + " rows but the hashes reach " + std::to_string(total) + where;
            return false;
        }

        L.ple = P;
        return true;
    }


    /*
        loadFeedForward(L, i):
        - the feed forward is the one part that does not care which mixer the
          layer uses, so both branches of loadLayers come through here.
          A mixture-of-experts layer is the same SwiGLU repeated 512 times
          with a router in front, which is why an Expert and a dense MLP are
          the same three matrices
    */
    bool loadFeedForward(LocalLayer& L, size_t i) {
        L.moe = spec.mlp == MLPKind::MoE && !cfg.denseLayer(i);

        if (L.moe) {
            L.router      = fetch(named(spec.names.router, i));
            L.routerBias  = fetchVector(named(spec.names.routerBias, i));
            L.sharedScale = fetch(named(spec.names.sharedScale, i));
            L.shared.gate = fetch(named(spec.names.sharedGate, i));
            L.shared.up   = fetch(named(spec.names.sharedUp, i));
            L.shared.down = fetch(named(spec.names.sharedDown, i));

            /* the scale is only demanded of an architecture that names one */
            const bool wantsShared = !spec.names.sharedGate.empty();
            const bool hasShared   = (L.sharedScale.valid() || spec.names.sharedScale.empty())
                                  && L.shared.gate.valid()
                                  && L.shared.up.valid()   && L.shared.down.valid();
            if (!L.router.valid() || (wantsShared && !hasShared)
                || (!spec.names.routerBias.empty() && !L.routerBias.storage)) {
                error = "missing router or shared expert for layer " + std::to_string(i);
                return false;
            }

            L.experts.resize(cfg.numExperts);
            for (size_t e = 0; e < cfg.numExperts; ++e) {
                Expert& X = L.experts[e];
                X.gate = fetch(named(spec.names.expertGate, i, e));
                X.up   = fetch(named(spec.names.expertUp,   i, e));
                X.down = fetch(named(spec.names.expertDown, i, e));

                if (!X.gate.valid() || !X.up.valid() || !X.down.valid()) {
                    error = "missing expert " + std::to_string(e)
                          + " of layer " + std::to_string(i);
                    return false;
                }
            }
            return true;
        }

        if (!spec.names.gateUp.empty()) {
            Weight fused = fetch(named(spec.names.gateUp, i));
            if (!fused.valid()) { error = "missing " + named(spec.names.gateUp, i); return false; }
            L.gate = rowSlice(fused, 0, cfg.intermediate);
            L.up   = rowSlice(fused, cfg.intermediate, 2 * cfg.intermediate);
        } else {
            if (!spec.names.gate.empty()) L.gate = fetch(named(spec.names.gate, i));
            L.up = fetch(named(spec.names.up, i));
            L.up.bias = fetchVector(named(spec.names.upBias, i));
        }

        L.down = fetch(named(spec.names.down, i));
        L.down.bias = fetchVector(named(spec.names.downBias, i));

        if (!L.up.valid() || !L.down.valid()) {
            error = "missing mlp weights for layer " + std::to_string(i);
            return false;
        }
        return true;
    }


    size_t parameterCount() const { return weights.parameterCount(); }


    /* ===================================================================== //
        Moving the weights onto the device

        The weights were already narrowed on the way in, so there is nothing
        to convert here - the codes and scales the CPU kernels read are the
        same bytes the card gets. Uploading is a copy and a pointer.
    // ===================================================================== */

    struct DeviceReport {
        bool        ok         = false;
        size_t      matrices   = 0;
        size_t      bytes      = 0;
        size_t      hostFreed  = 0;     // RAM handed back after uploading
        size_t      streamed   = 0;     // of bytes, sent while loading - never in RAM
        size_t      budget     = 0;
        size_t      layersOnDevice = 0;
        size_t      layersTotal    = 0;
        bool        headOnDevice   = false;
        bool        partial        = false;
        std::string error;
    };

    /*
        forEachMatrix(visit):
        - every matrix a matmul reads. The embedding table is not here: it
          is row-gathered on the host and never multiplied by. When lm_head
          is tied it IS that table, and appears once, as lmHead.
        - the linear-attention and mixture-of-experts weights are included,
          so a Qwen3-Next layer uploads as readily as an attention one
    */
    template <typename Visit>
    static void forEachInLayer(LocalLayer& L, Visit visit) {
        visit(L.q); visit(L.k); visit(L.v); visit(L.o);
        visit(L.gate); visit(L.up); visit(L.down);

        visit(L.linQKV); visit(L.linA); visit(L.linB);
        visit(L.linZ);   visit(L.linOut);

        visit(L.router); visit(L.sharedScale);
        visit(L.shared.gate); visit(L.shared.up); visit(L.shared.down);
        for (Expert& e : L.experts) {
            visit(e.gate); visit(e.up); visit(e.down);
        }

        visit(L.linQ);  visit(L.linK);  visit(L.linV);
        visit(L.linFA); visit(L.linFB); visit(L.linGA); visit(L.linGB);
        visit(L.mlaQA); visit(L.mlaQB); visit(L.mlaKVA);
        visit(L.idxQB); visit(L.idxK);  visit(L.idxWeights); visit(L.idxGate);
        visit(L.hcAttn.fn); visit(L.hcFfn.fn);

        visit(L.grAttn.down); visit(L.grAttn.up); visit(L.grAttn.inject);
        visit(L.grFfn.down);  visit(L.grFfn.up);  visit(L.grFfn.inject);
        if (L.ple) { visit(L.ple->key); visit(L.ple->value); }
        visit(L.qsaQK);
    }

    template <typename Visit>
    void forEachMatrix(Visit visit) {
        visit(lmHead);
        for (LocalLayer& L : layers) forEachInLayer(L, visit);
    }

    /*
        deviceFootprint():
        - what toDevice() would allocate, so a model that will not fit can
          be turned away before half of it has crossed the bus
    */
    size_t deviceFootprint() {
        size_t total = 0;
        std::vector<const void*> seen;

        forEachMatrix([&](Weight& w) {
            const void* host = w.hostBytes();
            if (!host) return;
            for (const void* p : seen) if (p == host) return;
            seen.push_back(host);
            total += w.deviceBytes();
        });

        return total;
    }

    /*
        toDevice():
        - after this returns true, apply() routes through the GPU with no
          other change anywhere: the dispatch is a field on Weight, not a
          flag threaded through the forward pass.
        - deduplicated by host pointer. A tied lm_head is literally the
          embedding table, and on a 150k vocab that is over a gigabyte that
          would otherwise sit in VRAM twice
        - a weight the card will not take keeps devType None and runs on
          the CPU, which is why a partial upload is a slower model rather
          than a broken one
    */
    /*
        toDevice(plan):
        - uploads as much as the budget allows and leaves the rest on the
          CPU. Partial offload needs no machinery in the forward pass at
          all: apply() already dispatches on each weight's own devType, so
          a matrix that never made it across simply runs the CPU kernel,
          and a layer split down the middle is not a special case.
        - it is not fast. A token still reads every weight once, so the
          time is roughly cpuBytes/60GB/s + gpuBytes/400GB/s and the CPU
          half dominates the moment it is more than a sliver. The point is
          that a model one gigabyte too large runs a bit slower instead of
          not at all.
        - whole layers go or do not go. Splitting one would work, but "38
          of 40 layers" is something you can reason about and "72% of the
          matrices" is not.
    */
    DeviceReport toDevice(const OffloadPlan& plan = {}, const LoadProgress& onProgress = {}) {
        ++deviceEpoch;
        DeviceReport report;
        report.layersTotal = layers.size();

        if (!gpu::available()) { report.error = gpu::lastError(); return report; }

        const size_t needed = deviceFootprint();

        /*
            What is free, less a reserve. The reserve is not superstition:
            the scratch buffers that stage activations grow with the prompt
            (a 512-token prefill against a 150k vocab is 300MB by itself),
            and the desktop compositor wants its own VRAM back the moment
            anything else on the machine redraws.
        */
        /* free memory already reflects what streamed during load; an explicit
           budget does not, so that comes off it here */
        size_t budget = plan.vramBudget
            ? (plan.vramBudget > streamedBytes ? plan.vramBudget - streamedBytes : 0)
            : deviceBudget(plan);
        report.budget = budget + streamedBytes;

        /* what we expect to actually send, fixed here rather than read off
           `budget` - that shrinks as layers commit, and a progress total
           that shrinks while the numerator grows reports over 100% */
        const size_t plannedTotal = std::min(needed, budget);

        struct Uploaded {
            const void*    host;
            gpu::BufferRef dev;
            gpu::BufferRef scales;
            DevDType       type;
        };

        std::vector<Uploaded> seen;
        bool failed = false;

        /* what this weight would add, counting a shared matrix only once */
        auto costOf = [&](Weight& w) -> size_t {
            if (!w.valid() || w.onDevice()) return 0;
            const void* host = w.hostBytes();
            if (!host) return 0;
            for (const Uploaded& e : seen) if (e.host == host) return 0;
            return w.deviceBytes();
        };

        auto upload = [&](Weight& w) {
            if (failed || !w.valid() || w.onDevice()) return;

            const void* host = w.hostBytes();
            if (!host) return;              // a view that would need gathering

            for (const Uploaded& e : seen) {
                if (e.host != host) continue;
                w.dev = e.dev; w.devScales = e.scales; w.devType = e.type;
                return;
            }

            gpu::BufferRef buffer, scales;
            DevDType       type;

            if (w.isQuant()) {
                /* both kernels index scales per block of 32 along K, which
                   quant::quantize guarantees by refusing anything else */
                buffer = gpu::upload(w.q.quants.get(), w.quantCodeBytes());
                scales = buffer ? gpu::upload(w.q.scales.get(), w.quantScaleBytes()) : nullptr;
                switch (w.q.type) {
                    case quant::Type::Q4: type = DevDType::Q4; break;
                    case quant::Type::Q3: type = DevDType::Q3; break;
                    case quant::Type::Q2: type = DevDType::Q2; break;
                    default:              type = DevDType::Q8; break;
                }
            } else if (w.isBF16()) {
                buffer = gpu::upload(host, w.deviceBytes());
                type   = DevDType::BF16;
            } else {
                buffer = gpu::upload(host, w.deviceBytes());
                type   = DevDType::F32;
            }

            if (!buffer || (w.isQuant() && !scales)) {
                failed = true;
                report.error = gpu::lastError();
                return;
            }

            w.dev = buffer; w.devScales = scales; w.devType = type;
            seen.push_back({host, buffer, scales, type});

            ++report.matrices;
            report.bytes += w.deviceBytes();
            if (onProgress)
                onProgress(report.bytes, plannedTotal,
                           "uploading to " + gpu::deviceName());
        };

        /*
            The output projection goes first. It is read once per token like
            everything else, so nothing is gained by its position - but it
            is a single large matrix, and having it either wholly on or
            wholly off keeps the layer arithmetic below honest.
        */
        if (costOf(lmHead) <= budget) {
            report.bytes = 0;
            const size_t cost = costOf(lmHead);
            upload(lmHead);
            report.headOnDevice = !failed && lmHead.onDevice();
            if (report.headOnDevice) budget -= cost;
        }

        for (LocalLayer& L : layers) {
            if (failed) break;

            size_t cost = 0;
            forEachInLayer(L, [&](Weight& w) { cost += costOf(w); });

            if (cost > budget) break;       // stop at the first that will not fit

            forEachInLayer(L, upload);
            if (failed) break;

            budget -= cost;
            ++report.layersOnDevice;
        }

        if (failed) { toHost(); return report; }

        /* the totals cover what went across while loading as well */
        report.bytes    += streamedBytes;
        report.matrices += streamed.size();
        report.streamed  = streamedBytes;

        report.partial = report.layersOnDevice < report.layersTotal || !report.headOnDevice;

        /*
            Drop the host copy of everything the card now holds.

            Without this, --gpu costs exactly as much system RAM as running
            on the CPU did - the weights sit in VRAM and in the heap at the
            same time. Measured on Qwen3-8B that was 16.6 GB resident for a
            model the GPU was doing all the work for, which on a 32GB
            machine leaves no room for a desktop: the kernel OOM-killer
            takes the process the moment an editor starts.

            Only what actually went across is released, so under a partial
            offload the layers still running on the CPU keep their weights
            and stay usable.

            The embedding table is deliberately untouched. It is row-
            gathered on the host every token and never multiplied by, so it
            is not in forEachMatrix and nothing here can reach it. A tied
            lm_head shares its storage through a shared_ptr, so releasing
            the lm_head view leaves the table itself alive.

            The cost is that toHost() has nothing to fall back to
            afterwards. Pass releaseHost false when a run needs to compare
            the two paths against each other, which is what the test suite
            does.
        */
        if (plan.releaseHost) {
            forEachMatrix([&](Weight& w) {
                if (!w.onDevice()) return;
                w.bf16 = Tensor<uint16_t>();
                w.f32  = Tensor<float>();
                w.q    = quant::QuantTensor();
                // the bias stays: apply() still folds it on the host
            });

            /*
                and then at the level that actually owns the bytes. A Weight
                is a view - ModelWeights keeps the storage - so clearing the
                views above drops one reference each and frees nothing on
                its own. This is the line that returns the memory.
            */
            report.hostFreed = weights.releaseUnreferenced();
            hostReleased = true;
        }

        report.ok = true;
        return report;
    }

    /* true once toDevice() has dropped the host weights, after which the
       CPU path is no longer available without reloading */
    bool hostReleased = false;
    size_t deviceEpoch = 0;

    /*
        drops every device buffer and puts the forward pass back on the CPU.
        Only meaningful when the host copy was kept - see toDevice's
        releaseHost. A matrix that streamed to the device while loading
        never had one, so it keeps its buffer: dropping it would lose the
        weight, not move it
    */
    void toHost() {
        ++deviceEpoch;
        std::unordered_set<const gpu::Buffer*> keep;
        for (const auto& [name, s] : streamed) keep.insert(s.dev.get());
        forEachMatrix([&](Weight& w) {
            if (w.dev && keep.count(w.dev.get())) return;
            w.dev.reset();
            w.devScales.reset();
            w.devType = DevDType::None;
        });
    }


    /* ===================================================================== //
        Forward
    // ===================================================================== */

    void normRow(const float* x, const Tensor<float>& w, const Tensor<float>& b,
                 float* out, size_t n) const {
        if (spec.norm == NormKind::RMSNorm)
            rmsNormRow(x, w.ptr, out, n, cfg.normEps, spec.normWeightOffset);
        else layerNormRow(x, w.ptr, b.storage ? b.ptr : nullptr, out, n, cfg.normEps);
    }

    float activation(float x) const {
        return spec.act == ActKind::SiLU ? siluOf(x) : geluTanhOf(x);
    }

    static void widenRow(const Weight& table, size_t index, float* out, size_t n) {
        if (table.isQuant()) { quant::dequantRow(table.q, index, out); return; }
        if (table.isFP8())   { table.f8.dequantRow(index, out); return; }

        if (table.isBF16()) {
            const uint16_t* row = table.bf16.ptr + index * n;
            for (size_t i = 0; i < n; ++i)
                out[i] = std::bit_cast<float>(static_cast<uint32_t>(row[i]) << 16);
        } else {
            const float* row = table.f32.ptr + index * n;
            std::copy(row, row + n, out);
        }
    }


    /*
        ropeAngles(at, rot, cs, sn) and rotateHead(x, half, cs, sn):
        - the cosines and sines for one token at rotary position `at`
          (time, height, width), then one head rotated by them, pairing
          dimension j with j + rot/2. Each frequency reads the axis ropeAxis
          gives it, or the time axis when the model has no M-RoPE - for text
          the three are equal and this is ordinary RoPE exactly.
        - a rotation narrower than the model's own (an indexer head shorter
          than the rotary width) works out its frequencies over its own
          span, as ropeRow does
    */
    void ropeAngles(const int32_t* at, size_t rot, float* cs, float* sn) const {
        const bool own = rot == cfg.rotaryDims() && cfg.rotaryFrequencies.size() == rot / 2;
        for (size_t j = 0; j < rot / 2; ++j) {
            const float frequency = own ? cfg.rotaryFrequencies[j]
                : 1.0f / std::pow(cfg.ropeTheta, float(2 * j) / float(rot));
            const size_t axis = own && j < cfg.ropeAxis.size() ? cfg.ropeAxis[j] : 0;
            const float angle = float(at[axis]) * frequency;
            cs[j] = std::cos(angle);
            sn[j] = std::sin(angle);
        }
    }

    static void rotateHead(float* x, size_t half, const float* cs, const float* sn) {
        for (size_t j = 0; j < half; ++j) {
            const float a = x[j], b = x[j + half];
            x[j] = a * cs[j] - b * sn[j];
            x[j + half] = b * cs[j] + a * sn[j];
        }
    }

    /*
        indexKeysFor(h, L, layer, count, startPos, cache, queries):
        - Qwen4's indexer, the part that runs once per token. One projection
          gives every index head's query and one shared index key. The
          queries are normalised and rotated and handed back for scoring;
          the key is kept as it comes, and each time a group of qsaCompress
          keys completes, their mean - normalised, then rotated to the
          group's FIRST position - becomes that group's compressed key
    */
    void indexKeysFor(const float* h, const LocalLayer& L, size_t layer, size_t count,
                      size_t startPos, LocalCache& cache, std::vector<float>& queries) const {
        const size_t IH = cfg.qsaHeads, ID = cfg.qsaHeadDim, C = cfg.qsaCompress;
        const size_t rot = std::min(cfg.rotaryDims(), ID);
        std::vector<float> qk(count * (IH + 1) * ID);
        apply(h, L.qsaQK, qk.data(), count);

        queries.assign(count * IH * ID, 0.0f);
        float* raw  = cache.indexKeys[layer].data();
        float* pool = cache.poolKeys[layer].data();
        std::vector<float> cs(rot / 2), sn(rot / 2);

        for (size_t t = 0; t < count; ++t) {
            const size_t pos = startPos + t;
            const float* row = &qk[t * (IH + 1) * ID];

            ropeAngles(cache.ropeAt(pos), rot, cs.data(), sn.data());
            for (size_t head = 0; head < IH; ++head) {
                float* qh = &queries[(t * IH + head) * ID];
                rmsNormRow(row + head * ID, L.qsaQNorm.ptr, qh, ID, cfg.normEps, 1.0f);
                rotateHead(qh, rot / 2, cs.data(), sn.data());
            }
            std::copy(row + IH * ID, row + (IH + 1) * ID, raw + pos * ID);

            if ((pos + 1) % C == 0) {
                const size_t group = pos / C;
                float* into = pool + group * ID;
                std::fill(into, into + ID, 0.0f);
                for (size_t j = group * C; j <= pos; ++j)
                    for (size_t d = 0; d < ID; ++d) into[d] += raw[j * ID + d];
                for (size_t d = 0; d < ID; ++d) into[d] /= static_cast<float>(C);
                rmsNormRow(into, L.qsaKNorm.ptr, into, ID, cfg.normEps, 1.0f);
                ropeAngles(cache.ropeAt(group * C), rot, cs.data(), sn.data());
                rotateHead(into, rot / 2, cs.data(), sn.data());
            }
        }
    }

    /*
        selectIndexedKeys(query, layer, position, cache, keys):
        - which keys the query at `position` may see. While no more than
          qsaBudget / qsaCompress groups are complete that is all of them, and
          true says so. Past that, each complete group is scored by summing,
          over the index heads, the ReLU of the head's query against the
          group's compressed key; the best qsaBudget / qsaCompress groups
          give their keys, the group still filling gives its own whatever it
          scores, and false hands back that sorted list
    */
    bool selectIndexedKeys(const float* query, size_t layer, size_t position,
                           const LocalCache& cache, std::vector<uint32_t>& keys) const {
        const size_t IH = cfg.qsaHeads, ID = cfg.qsaHeadDim, C = cfg.qsaCompress;
        const size_t complete = (position + 1) / C, budget = cfg.qsaBudget / C;
        if (complete <= budget) return true;

        const float* pool = cache.poolKeys[layer].data();
        const float inv = 1.0f / std::sqrt(static_cast<float>(ID));
        std::vector<std::pair<float, uint32_t>> scored(complete);
        for (size_t g = 0; g < complete; ++g) {
            float s = 0.0f;
            for (size_t head = 0; head < IH; ++head)
                s += std::max(0.0f, kernels::dot(query + head * ID, pool + g * ID, ID));
            scored[g] = {s * inv, static_cast<uint32_t>(g)};
        }
        std::partial_sort(scored.begin(), scored.begin() + static_cast<long>(budget), scored.end(),
                          [](const auto& a, const auto& b) {
                              return a.first > b.first || (a.first == b.first && a.second < b.second);
                          });

        keys.clear();
        for (size_t n = 0; n < budget; ++n)
            for (size_t j = 0; j < C; ++j)
                keys.push_back(static_cast<uint32_t>(scored[n].second * C + j));
        for (size_t j = complete * C; j <= position; ++j) keys.push_back(static_cast<uint32_t>(j));
        std::sort(keys.begin(), keys.end());
        return false;
    }

    /*
        attentionMixer(h, L, layer, count, startPos, cache, out):
        - ordinary softmax attention, with two options the newer models add.
          attnOutputGate makes q_proj emit twice the query width, the second
          half of EACH HEAD being a gate applied to that head's output - the
          halves interleave per head, they are not two halves of the matrix.
          A partial rotary factor rotates only the leading dimensions of each
          head and leaves the rest carrying no position at all.
    */
    void attentionMixer(const float* h, const LocalLayer& L, size_t layer,
                        size_t count, size_t startPos, LocalCache& cache,
                        float* out, const std::string& tag, LocalTrace* trace) const {
        const size_t D  = cfg.headDim;
        const size_t QW = cfg.qWidth();
        const size_t KW = cfg.kvWidth();
        const size_t qStride = spec.attnOutputGate ? D * 2 : D;

        std::vector<float> q(count * cfg.nHead * qStride);
        std::vector<float> k(count * KW), v(count * KW), attn(count * QW);

        /*
            the reference dumps queries without the gate interleaved into
            them, so the trace compacts the query halves back together rather
            than handing over the strided buffer as it stands
        */
        auto traceQ = [&](const std::string& name) {
            if (!trace) return;
            std::vector<float> flat(count * QW);
            for (size_t t = 0; t < count; ++t)
                for (size_t head = 0; head < cfg.nHead; ++head)
                    std::copy(&q[t * cfg.nHead * qStride + head * qStride],
                              &q[t * cfg.nHead * qStride + head * qStride] + D,
                              &flat[t * QW + head * D]);
            trace->add(name, flat.data(), flat.size());
        };

        apply(h, L.q, q.data(), count);
        apply(h, L.k, k.data(), count);
        apply(h, L.v, v.data(), count);

        for (size_t t = 0; t < count; ++t) {
            if (spec.qkNorm) {
                for (size_t head = 0; head < cfg.nHead; ++head) {
                    float* qh = &q[t * cfg.nHead * qStride + head * qStride];
                    rmsNormRow(qh, L.qNorm.ptr, qh, D, cfg.normEps, spec.normWeightOffset);
                }
                for (size_t head = 0; head < cfg.nKVHead; ++head)
                    rmsNormRow(&k[t * KW + head * D], L.kNorm.ptr,
                               &k[t * KW + head * D], D, cfg.normEps, spec.normWeightOffset);
            }
        }
        if (trace && spec.qkNorm) {
            traceQ(tag + "qnorm");
            trace->add(tag + "knorm", k.data(), count * KW);
        }

        /* rotate. With a gate present the query rows are strided, so each
           head is rotated on its own rather than as one contiguous run */
        if (spec.pos == PosKind::RoPE) {
            const size_t rot = cfg.rotaryDims(), half = rot / 2;
            std::vector<float> cs(half), sn(half);
            for (size_t t = 0; t < count; ++t) {
                ropeAngles(cache.ropeAt(startPos + t), rot, cs.data(), sn.data());
                for (size_t head = 0; head < cfg.nHead; ++head)
                    rotateHead(&q[t * cfg.nHead * qStride + head * qStride], half, cs.data(), sn.data());
                for (size_t head = 0; head < cfg.nKVHead; ++head)
                    rotateHead(&k[t * KW + head * D], half, cs.data(), sn.data());
            }
            if (trace) {
                traceQ(tag + "qrope");
                trace->add(tag + "krope", k.data(), count * KW);
            }
        }

        for (size_t t = 0; t < count; ++t) {
            std::copy(&k[t * KW], &k[t * KW] + KW,
                      cache.keys[layer].begin() + static_cast<long>((startPos + t) * KW));
            std::copy(&v[t * KW], &v[t * KW] + KW,
                      cache.values[layer].begin() + static_cast<long>((startPos + t) * KW));
        }

        /* Qwen4's indexer: its keys go into the cache now, so that every
           query below can be scored against all the groups complete by then */
        std::vector<float> indexQueries;
        if (L.qsaQK.valid()) indexKeysFor(h, L, layer, count, startPos, cache, indexQueries);

        if (!L.qsaQK.valid()) {
            kernels::attention(q.data(), cache.keys[layer].data(), cache.values[layer].data(),
                attn.data(), count, startPos, cfg.nHead, cfg.nKVHead, D, qStride,
                cfg.attentionWindow(layer));
        } else {
            /*
                The indexer narrows a query's keys only once the context is
                past its budget. A query it leaves alone attends exactly as
                any other layer's does; one it narrows attends over the keys
                it chose and no others
            */
            std::vector<uint32_t> chosen;
            std::vector<float> scores;
            const float invSqrtD = 1.0f / std::sqrt(static_cast<float>(D));

            for (size_t t = 0; t < count; ++t) {
                const size_t position = startPos + t;
                float* qt = &q[t * cfg.nHead * qStride];

                if (selectIndexedKeys(&indexQueries[t * cfg.qsaHeads * cfg.qsaHeadDim],
                                      layer, position, cache, chosen)) {
                    kernels::attention(qt, cache.keys[layer].data(), cache.values[layer].data(),
                        &attn[t * QW], 1, position, cfg.nHead, cfg.nKVHead, D, qStride,
                        cfg.attentionWindow(layer), false);
                    continue;
                }

                scores.resize(chosen.size());
                for (size_t head = 0; head < cfg.nHead; ++head) {
                    const size_t kvHead = head / cfg.group();
                    const float* qh = qt + head * qStride;

                    float best = -1e30f;
                    for (size_t n = 0; n < chosen.size(); ++n) {
                        scores[n] = kernels::dot(qh, &cache.keys[layer][chosen[n] * KW + kvHead * D], D)
                                  * invSqrtD;
                        best = std::max(best, scores[n]);
                    }
                    float sum = 0.0f;
                    for (float& sc : scores) { sc = std::exp(sc - best); sum += sc; }
                    const float invSum = 1.0f / sum;

                    float* o = &attn[t * QW + head * D];
                    std::fill(o, o + D, 0.0f);
                    for (size_t n = 0; n < chosen.size(); ++n) {
                        const float w = scores[n] * invSum;
                        const float* vh = &cache.values[layer][chosen[n] * KW + kvHead * D];
                        for (size_t d = 0; d < D; ++d) o[d] += w * vh[d];
                    }
                }
            }
        }

        if (spec.attnOutputGate) for (size_t t = 0; t < count; ++t)
            for (size_t head = 0; head < cfg.nHead; ++head) {
                const float* g = &q[(t * cfg.nHead + head) * qStride + D];
                float* o = &attn[(t * cfg.nHead + head) * D];
                for (size_t d = 0; d < D; ++d) o[d] *= sigmoidOf(g[d]);
            }

        apply(attn.data(), L.o, out, count);
        if (trace) trace->add(tag + "attnout", out, count * cfg.hidden);
    }


    /*
        causalConvolution(in, count, CW, K, kernel, window, out):
        - each channel mixed with its previous K-1 timesteps, then SiLU. The
          window carries the last K-1 inputs between calls, which is what
          makes decoding one token at a time agree with a whole prompt
    */
    static void causalConvolution(const float* in, size_t count, size_t CW, size_t K,
                                  const float* kernel, std::vector<float>& window, float* out) {
        for (size_t t = 0; t < count; ++t) {
            for (size_t c = 0; c < CW; ++c) {
                float acc = 0.0f;
                for (size_t j = 0; j < K; ++j) {
                    const long at = static_cast<long>(t) - static_cast<long>(K - 1)
                                  + static_cast<long>(j);
                    /* a negative index reaches back into the carried
                       window, whose last entry is the most recent input */
                    const float xv = (at >= 0)
                        ? in[static_cast<size_t>(at) * CW + c]
                        : window[static_cast<size_t>(static_cast<long>(K) - 1 + at) * CW + c];
                    acc += kernel[c * K + j] * xv;
                }
                out[t * CW + c] = siluOf(acc);
            }
        }

        /* carry the last K-1 inputs forward for the next call */
        std::vector<float> next((K - 1) * CW, 0.0f);
        for (size_t i = 0; i < K - 1; ++i) {
            const long at = static_cast<long>(count) - static_cast<long>(K - 1)
                          + static_cast<long>(i);
            const size_t from = (at >= 0) ? static_cast<size_t>(at)
                                          : static_cast<size_t>(static_cast<long>(K) - 1 + at);
            const float* src = (at >= 0) ? &in[from * CW] : &window[from * CW];
            std::copy(src, src + CW, &next[i * CW]);
        }
        window.swap(next);
    }


    /*
        gatedDeltaNetMixer(...):
        - linear attention. Instead of keeping every past key and value and
          scoring against all of them, each head carries ONE [keyDim, valueDim]
          matrix of state. A token decays that state, writes itself into it
          with a delta rule, and reads its output back out of it.
        - the consequence is that cost per token is constant rather than
          growing with the context, which is the whole reason the architecture
          exists. It also means these layers contribute nothing to the cache.
        - the causal convolution in front of it mixes each channel with the
          previous three timesteps, so the carried window is what makes
          decoding one token at a time agree with processing them together.
    */
    void gatedDeltaNetMixer(const float* h, const LocalLayer& L, size_t layer,
                            size_t count, LocalCache& cache,
                            float* out, const std::string& tag, LocalTrace* trace) const {
        const size_t KW = cfg.linKeyWidth();
        const size_t VW = cfg.linValueWidth();
        const size_t CW = cfg.linConvWidth();
        const size_t KD = cfg.linKeyDim;
        const size_t VD = cfg.linValueDim;
        const size_t nV = cfg.linValueHeads;
        const size_t group = cfg.linGroup();
        const size_t K = cfg.convKernel;

        std::vector<float> qkv(count * CW), z(count * VW);
        std::vector<float> a(count * nV), b(count * nV);

        if (spec.linFusedQKVZ) {
            /*
                Two matrices instead of four, and both laid out PER KEY HEAD:
                one key head's q, then its k, then its group of value heads'
                v, then that same group's z, and only then the next key head.
                Slicing the output into four blocks would interleave every
                part's heads with each other - the numbers stay plausible and
                the answer is wrong - so it is de-interleaved head by head.
            */
            const size_t nK = cfg.linKeyHeads;
            const size_t stride = 2 * KD + 2 * group * VD;
            const size_t baStride = 2 * group;

            std::vector<float> fused(count * nK * stride);
            std::vector<float> ba(count * nK * baStride);
            apply(h, L.linQKV, fused.data(), count);
            apply(h, L.linA,   ba.data(),    count);

            for (size_t t = 0; t < count; ++t)
                for (size_t kHead = 0; kHead < nK; ++kHead) {
                    const float* head = &fused[t * nK * stride + kHead * stride];
                    const float* pair = &ba[t * nK * baStride + kHead * baStride];

                    std::copy(head,      head + KD,     &qkv[t * CW + kHead * KD]);
                    std::copy(head + KD, head + 2 * KD, &qkv[t * CW + KW + kHead * KD]);

                    for (size_t j = 0; j < group; ++j) {
                        const size_t vHead = kHead * group + j;
                        const float* vSrc = head + 2 * KD + j * VD;
                        const float* zSrc = vSrc + group * VD;

                        std::copy(vSrc, vSrc + VD, &qkv[t * CW + 2 * KW + vHead * VD]);
                        std::copy(zSrc, zSrc + VD, &z[t * VW + vHead * VD]);

                        b[t * nV + vHead] = pair[j];
                        a[t * nV + vHead] = pair[group + j];
                    }
                }
        } else {
            apply(h, L.linQKV, qkv.data(), count);
            apply(h, L.linZ,   z.data(),   count);
            apply(h, L.linA,   a.data(),   count);
            apply(h, L.linB,   b.data(),   count);
        }

        if (trace) {
            trace->add(tag + "qkv", qkv.data(), count * CW);
            trace->add(tag + "z", z.data(), count * VW);
            trace->add(tag + "a", a.data(), count * nV);
            trace->add(tag + "b", b.data(), count * nV);
        }

        /* ---- causal depthwise convolution, kernel K, per channel -------- */
        std::vector<float> conv(count * CW);
        causalConvolution(qkv.data(), count, CW, K, L.linConv.ptr, cache.convWindow[layer],
                          conv.data());
        if (trace) trace->add(tag + "conv", conv.data(), count * CW);

        /* ---- the recurrence -------------------------------------------- */
        std::vector<float>& state = cache.recurrent[layer];     // nV * KD * VD
        std::vector<float> core(count * VW);
        std::vector<float> qh(KD), kh(KD), kv(VD), delta(VD);

        for (size_t t = 0; t < count; ++t) {
            const float* qRow = &conv[t * CW];
            const float* kRow = qRow + KW;
            const float* vRow = kRow + KW;

            for (size_t vHead = 0; vHead < nV; ++vHead) {
                const size_t kHead = vHead / group;

                /* q and k are unit-normalised so the state cannot be driven
                   by their magnitude, then q is scaled by the head width */
                std::copy(qRow + kHead * KD, qRow + kHead * KD + KD, qh.begin());
                std::copy(kRow + kHead * KD, kRow + kHead * KD + KD, kh.begin());
                l2normalise(qh.data(), KD);
                l2normalise(kh.data(), KD);

                const float qScale = 1.0f / std::sqrt(static_cast<float>(KD));
                for (size_t i = 0; i < KD; ++i) qh[i] *= qScale;

                const float aPlusBias = a[t * nV + vHead] + L.linDtBias.ptr[vHead];
                const float g = -std::exp(L.linALog.ptr[vHead]) * softplusOf(aPlusBias);
                const float decay = std::exp(g);
                const float beta = sigmoidOf(b[t * nV + vHead]);

                float* S = &state[vHead * KD * VD];

                kernels::deltaStep(S, kh.data(), qh.data(), vRow + vHead * VD,
                    &decay, false, beta, KD, VD, &core[t * VW + vHead * VD], kv.data(), delta.data());
            }
        }

        /* ---- normalise each head, gated by z, then project out ---------- */
        for (size_t t = 0; t < count; ++t)
            for (size_t vHead = 0; vHead < nV; ++vHead) {
                float* o = &core[t * VW + vHead * VD];
                /* the gated norm stores its scale directly, unlike the
                   ordinary norms in this same architecture */
                rmsNormRow(o, L.linNorm.ptr, o, VD, cfg.normEps);
                const float* gate = &z[t * VW + vHead * VD];
                if (cfg.linGateSigmoid) for (size_t d = 0; d < VD; ++d) o[d] *= sigmoidOf(gate[d]);
                else                    for (size_t d = 0; d < VD; ++d) o[d] *= siluOf(gate[d]);
            }
        if (trace) trace->add(tag + "gatednorm", core.data(), count * VW);

        apply(core.data(), L.linOut, out, count);
        if (trace) trace->add(tag + "attnout", out, count * cfg.hidden);
    }


    /*
        kimiDeltaMixer(...):
        - Kimi Delta Attention, GLM-5.3's linear layers. The same delta-rule
          state as Gated DeltaNet, one [dim, dim] matrix per head, with three
          differences:
            - the decay is per KEY CHANNEL, not one number per head. Each row
              of the state forgets at its own rate, set by a low-rank
              projection of the token (f_a then f_b)
            - that decay is bounded: lower * sigmoid(...), so no channel can
              forget faster than e^lower per step
            - the output gate is a sigmoid of its own low-rank projection
              rather than SiLU of a full-width one
        - q, k and v come from separate projections, each with its own short
          convolution, stacked so the convolution code is shared
        - heads are independent, so a prompt is split across the pool head
          by head; within a head the tokens have to go in order
    */
    void kimiDeltaMixer(const float* h, const LocalLayer& L, size_t layer,
                        size_t count, LocalCache& cache,
                        float* out, const std::string& tag, LocalTrace* trace) const {
        const size_t nH = cfg.linKeyHeads;
        const size_t D  = cfg.linKeyDim;          // keys and values are the same width
        const size_t W  = nH * D;
        const size_t CW = 3 * W;
        const size_t K  = cfg.convKernel;

        std::vector<float> qkv(count * CW), part(count * W);
        const Weight* projections[] = {&L.linQ, &L.linK, &L.linV};
        for (size_t p = 0; p < 3; ++p) {
            apply(h, *projections[p], part.data(), count);
            for (size_t t = 0; t < count; ++t)
                std::copy(&part[t * W], &part[t * W] + W, &qkv[t * CW + p * W]);
        }

        std::vector<float> conv(count * CW);
        causalConvolution(qkv.data(), count, CW, K, L.linConv.ptr, cache.convWindow[layer],
                          conv.data());
        if (trace) trace->add(tag + "conv", conv.data(), count * CW);

        /* the forget gate, as a log-decay per channel, and the write strength */
        std::vector<float> rank(count * L.linFA.outDim), decay(count * W), beta(count * nH);
        apply(h, L.linFA, rank.data(), count);
        apply(rank.data(), L.linFB, decay.data(), count);
        apply(h, L.linB, beta.data(), count);

        for (size_t t = 0; t < count; ++t)
            for (size_t head = 0; head < nH; ++head) {
                const float rate = std::exp(L.linALog.ptr[head]);
                for (size_t d = 0; d < D; ++d) {
                    const size_t c = head * D + d;
                    const float f = decay[t * W + c] + L.linDtBias.ptr[c];
                    const float g = cfg.linSafeGate ? cfg.linLowerBound * sigmoidOf(rate * f)
                                                    : -rate * softplusOf(f);
                    decay[t * W + c] = std::exp(g);
                }
            }
        for (float& b : beta) b = sigmoidOf(b);

        /* ---- the recurrence, one head per job ---------------------------- */
        std::vector<float>& state = cache.recurrent[layer];     // nH * D * D
        std::vector<float> core(count * W);
        const float qScale = 1.0f / std::sqrt(static_cast<float>(D));

        kernels::Pool::instance().run(nH, [&](size_t begin, size_t end) {
            std::vector<float> qh(D), kh(D), kv(D), delta(D);

            for (size_t head = begin; head < end; ++head) {
                float* S = &state[head * D * D];

                for (size_t t = 0; t < count; ++t) {
                    const float* row = &conv[t * CW];
                    std::copy(row + head * D,         row + head * D + D,         qh.begin());
                    std::copy(row + W + head * D,     row + W + head * D + D,     kh.begin());
                    const float* vh = row + 2 * W + head * D;

                    l2normalise(qh.data(), D);
                    l2normalise(kh.data(), D);
                    for (size_t i = 0; i < D; ++i) qh[i] *= qScale;

                    const float* a = &decay[t * W + head * D];
                    kernels::deltaStep(S, kh.data(), qh.data(), vh, a, true, beta[t * nH + head],
                        D, D, &core[t * W + head * D], kv.data(), delta.data());
                }
            }
        });

        /* ---- normalise each head, gated by sigmoid, then project out ------ */
        std::vector<float> gate(count * W);
        rank.assign(count * L.linGA.outDim, 0.0f);
        apply(h, L.linGA, rank.data(), count);
        apply(rank.data(), L.linGB, gate.data(), count);

        for (size_t t = 0; t < count; ++t)
            for (size_t head = 0; head < nH; ++head) {
                float* o = &core[t * W + head * D];
                rmsNormRow(o, L.linNorm.ptr, o, D, cfg.normEps);
                const float* g = &gate[t * W + head * D];
                for (size_t d = 0; d < D; ++d) o[d] *= sigmoidOf(g[d]);
            }
        if (trace) trace->add(tag + "gatednorm", core.data(), count * W);

        apply(core.data(), L.linOut, out, count);
        if (trace) trace->add(tag + "attnout", out, count * cfg.hidden);
    }


    /*
        selectKeys(h, qResid, L, layer, count, startPos, cache, selection):
        - the indexer behind DeepSeek sparse attention, in GLM-5.3's pooled
          form. Every token leaves a small key; each run of indexKPool of them
          is folded into ONE pooled key, as a softmax-weighted average whose
          weights the tokens compute themselves. A query scores pools rather
          than tokens - relu(q . pool) per indexer head, summed under weights
          the query also computes - and keeps the indexTopK / indexKPool best
          pools, plus the unfinished pool at the end.
        - while a query can see no more pools than it is allowed to keep,
          it keeps all of them and the result is ordinary causal attention.
          That is checked first and the scoring skipped entirely, which is
          what every query in the first two thousand-odd tokens takes
        - the pooled keys are built once, when a pool's last token arrives,
          and cached; a decode step only ever adds to them
    */
    void selectKeys(const float* h, const float* qResid, const LocalLayer& L, size_t layer,
                    size_t count, size_t startPos, LocalCache& cache,
                    std::vector<KeySelection>& selection) const {
        const size_t Di = cfg.indexHeadDim, nI = cfg.indexHeads, P = cfg.indexKPool;
        const size_t budget = cfg.indexTopK / P;

        float* keys  = cache.indexKeys[layer].data();
        float* gates = cache.indexGates[layer].data();
        float* pools = cache.poolKeys[layer].data();

        std::vector<float> k(count * Di);
        apply(h, L.idxK, k.data(), count);
        apply(h, L.idxGate, gates + startPos * Di, count);

        std::vector<float> weight(P);
        for (size_t t = 0; t < count; ++t) {
            const size_t pos = startPos + t;
            layerNormRow(&k[t * Di], L.idxKNorm.ptr,
                         L.idxKNormBias.storage ? L.idxKNormBias.ptr : nullptr,
                         keys + pos * Di, Di, 1e-6f);

            /* this token completes a pool: fold its members into one key,
               channel by channel, by a softmax over the members */
            if ((pos + 1) % P != 0) continue;
            const size_t first = pos + 1 - P;
            float* pooled = pools + (pos / P) * Di;

            for (size_t d = 0; d < Di; ++d) {
                float best = -1e30f;
                for (size_t i = 0; i < P; ++i) {
                    weight[i] = gates[(first + i) * Di + d] + L.idxApe.ptr[i * Di + d];
                    best = std::max(best, weight[i]);
                }
                float sum = 0.0f;
                for (size_t i = 0; i < P; ++i) { weight[i] = std::exp(weight[i] - best); sum += weight[i]; }

                float acc = 0.0f;
                for (size_t i = 0; i < P; ++i) acc += weight[i] / sum * keys[(first + i) * Di + d];
                pooled[d] = acc;
            }
        }

        selection.assign(count, KeySelection{});

        bool anySparse = false;
        for (size_t t = 0; t < count; ++t)
            if ((startPos + t + 1) / P > budget || !cfg.indexTail) anySparse = true;
        if (!anySparse) return;

        std::vector<float> q(count * nI * Di), w(count * nI);
        apply(qResid, L.idxQB, q.data(), count);
        apply(h, L.idxWeights, w.data(), count);

        const float headScale = 1.0f / std::sqrt(static_cast<float>(nI));
        const float dimScale  = 1.0f / std::sqrt(static_cast<float>(Di));

        kernels::Pool::instance().run(count, [&](size_t begin, size_t end) {
            std::vector<float>  score;
            std::vector<size_t> order;

            for (size_t t = begin; t < end; ++t) {
                const size_t pos = startPos + t;
                const size_t complete = (pos + 1) / P;      // pools wholly at or before pos
                KeySelection& s = selection[t];

                if (complete <= budget && cfg.indexTail) continue;      // sees everything

                score.assign(complete, 0.0f);
                for (size_t p = 0; p < complete; ++p) {
                    float total = 0.0f;
                    for (size_t head = 0; head < nI; ++head) {
                        const float logit =
                            kernels::dot(&q[(t * nI + head) * Di], pools + p * Di, Di) * dimScale;
                        total += w[t * nI + head] * headScale * std::max(0.0f, logit);
                    }
                    score[p] = total;
                }

                const size_t keep = std::min(budget, complete);
                order.resize(complete);
                for (size_t p = 0; p < complete; ++p) order[p] = p;
                std::nth_element(order.begin(), order.begin() + static_cast<long>(keep), order.end(),
                                 [&](size_t a, size_t b) { return score[a] > score[b]; });

                s.dense = false;
                s.keys.clear();
                for (size_t i = 0; i < keep; ++i)
                    for (size_t j = 0; j < P; ++j)
                        s.keys.push_back(static_cast<uint32_t>(order[i] * P + j));

                /* the pool still filling, whatever it would have scored */
                if (cfg.indexTail)
                    for (size_t j = complete * P; j <= pos; ++j)
                        s.keys.push_back(static_cast<uint32_t>(j));

                std::sort(s.keys.begin(), s.keys.end());
            }
        });
    }


    /*
        latentAttentionMixer(...):
        - multi-head latent attention, as DeepSeek introduced it and GLM-5.3
          uses it, without positional encoding at all.
        - every token is squeezed into one kvLoraRank-wide latent, and each
          head's key and value would be that latent times its own slice of
          kv_b_proj. Nothing ever expands it. Because both are linear,
              q . (Wk c)  =  (Wk^T q) . c       sum p (Wv c)  =  Wv (sum p c)
          so each query is folded through Wk once, scored straight against
          the cached latents, and the weighted latents are pushed through Wv
          once at the end. The cache holds the latents and nothing else.
        - which latents a query may score is the indexer's call; until the
          context outgrows its budget that is all of them
    */
    void latentAttentionMixer(const float* h, const LocalLayer& L, size_t layer,
                              size_t count, size_t startPos, LocalCache& cache,
                              std::vector<KeySelection>& selection, float* out,
                              const std::string& tag, LocalTrace* trace) const {
        const size_t R  = cfg.qLoraRank, C = cfg.kvLoraRank;
        const size_t Dn = cfg.qkNopeDim, Dv = cfg.vHeadDim;
        const size_t nH = cfg.nHead;
        const size_t perHead = Dn + Dv;                // kv_b_proj rows per head

        std::vector<float> qr(count * R), q(count * nH * Dn), kv(count * C), attn(count * nH * Dv);

        apply(h, L.mlaQA, qr.data(), count);
        for (size_t t = 0; t < count; ++t)
            rmsNormRow(&qr[t * R], L.mlaQANorm.ptr, &qr[t * R], R, cfg.normEps);
        apply(qr.data(), L.mlaQB, q.data(), count);

        float* latent = cache.keys[layer].data();
        apply(h, L.mlaKVA, kv.data(), count);
        for (size_t t = 0; t < count; ++t)
            rmsNormRow(&kv[t * C], L.mlaKVANorm.ptr, latent + (startPos + t) * C, C, cfg.normEps);

        /* a layer with its own indexer chooses afresh; one without reuses
           whatever the last one chose for these same queries */
        if (L.idxQB.valid())
            selectKeys(h, qr.data(), L, layer, count, startPos, cache, selection);

        const float scale = 1.0f / std::sqrt(static_cast<float>(Dn + cfg.qkRopeDim));
        const float* Wkv = L.mlaKVB.ptr;

        kernels::Pool::instance().run(count * nH, [&](size_t begin, size_t end) {
            std::vector<float> folded(C), context(C), scores;

            for (size_t job = begin; job < end; ++job) {
                const size_t t = job / nH, head = job % nH;
                const size_t pos = startPos + t;

                const float* qh = &q[(t * nH + head) * Dn];
                const float* Wk = Wkv + head * perHead * C;
                const float* Wv = Wk + Dn * C;

                std::fill(folded.begin(), folded.end(), 0.0f);
                for (size_t d = 0; d < Dn; ++d) {
                    const float qd = qh[d];
                    const float* row = Wk + d * C;
                    for (size_t c = 0; c < C; ++c) folded[c] += qd * row[c];
                }

                const bool dense = selection.size() <= t || selection[t].dense;
                const uint32_t* chosen = dense ? nullptr : selection[t].keys.data();
                const size_t n = dense ? pos + 1 : selection[t].keys.size();
                const auto keyAt = [&](size_t i) { return dense ? i : size_t(chosen[i]); };

                scores.resize(n);
                float best = -1e30f;
                for (size_t i = 0; i < n; ++i) {
                    scores[i] = kernels::dot(folded.data(), latent + keyAt(i) * C, C) * scale;
                    best = std::max(best, scores[i]);
                }

                float sum = 0.0f;
                for (size_t i = 0; i < n; ++i) { scores[i] = std::exp(scores[i] - best); sum += scores[i]; }
                const float inv = 1.0f / sum;

                std::fill(context.begin(), context.end(), 0.0f);
                for (size_t i = 0; i < n; ++i) {
                    const float p = scores[i] * inv;
                    const float* c = latent + keyAt(i) * C;
                    for (size_t j = 0; j < C; ++j) context[j] += p * c[j];
                }

                float* o = &attn[(t * nH + head) * Dv];
                for (size_t v = 0; v < Dv; ++v) o[v] = kernels::dot(Wv + v * C, context.data(), C);
            }
        });

        apply(attn.data(), L.o, out, count);
        if (trace) trace->add(tag + "attnout", out, count * cfg.hidden);
    }


    /*
        hcCollapse(x, hc, count, collapsed, post, comb):
        - manifold-constrained hyper-connections. The residual is S streams
          wide, and a block takes one input, so the streams are collapsed by
          a weighted sum. The weights come from the streams themselves: all
          S of them, RMS-normalised together, are projected by fn onto
              S    "pre"  weights   sigmoid, to collapse with
              S    "post" weights   2 * sigmoid, to expand the output with
              S*S  "comb" weights   how the streams mix with one another
        - comb is pushed toward doubly stochastic - rows and columns each
          summing to one - by alternately normalising them, which is what
          keeps mixing the streams from growing them layer after layer
        - post and comb are handed back for hcExpand after the block
    */
    void hcCollapse(const float* x, const HyperConnection& hc, size_t count,
                    float* collapsed, float* post, float* comb) const {
        const size_t H = cfg.hidden, S = cfg.streams();
        const size_t width = S * H, P = (2 + S) * S;
        const float eps = cfg.hcEps;

        std::vector<float> normed(count * width), mix(count * P);
        for (size_t t = 0; t < count; ++t) {
            const float* row = x + t * width;
            float sum = 0.0f;
            for (size_t i = 0; i < width; ++i) sum += row[i] * row[i];
            const float inv = 1.0f / std::sqrt(sum / static_cast<float>(width) + cfg.normEps);
            for (size_t i = 0; i < width; ++i) normed[t * width + i] = row[i] * inv;
        }
        apply(normed.data(), hc.fn, mix.data(), count);

        const float* base = hc.base.ptr;
        const float* gain = hc.scale.ptr;
        std::vector<float> pre(S);

        for (size_t t = 0; t < count; ++t) {
            const float* m = &mix[t * P];
            float* po = post + t * S;
            float* cb = comb + t * S * S;

            for (size_t n = 0; n < S; ++n) {
                pre[n] = sigmoidOf(m[n] * gain[0] + base[n]) + eps;
                po[n]  = 2.0f * sigmoidOf(m[S + n] * gain[1] + base[S + n]);
            }

            /* a softmax along each row, then Sinkhorn: columns, then rows
               and columns again, hcIters normalisations of columns in all */
            for (size_t i = 0; i < S; ++i) {
                float* r = cb + i * S;
                float best = -1e30f;
                for (size_t j = 0; j < S; ++j) {
                    r[j] = m[2 * S + i * S + j] * gain[2] + base[2 * S + i * S + j];
                    best = std::max(best, r[j]);
                }
                float sum = 0.0f;
                for (size_t j = 0; j < S; ++j) { r[j] = std::exp(r[j] - best); sum += r[j]; }
                for (size_t j = 0; j < S; ++j) r[j] = r[j] / sum + eps;
            }

            const auto columns = [&] {
                for (size_t j = 0; j < S; ++j) {
                    float sum = 0.0f;
                    for (size_t i = 0; i < S; ++i) sum += cb[i * S + j];
                    for (size_t i = 0; i < S; ++i) cb[i * S + j] /= sum + eps;
                }
            };
            const auto rows = [&] {
                for (size_t i = 0; i < S; ++i) {
                    float sum = 0.0f;
                    for (size_t j = 0; j < S; ++j) sum += cb[i * S + j];
                    for (size_t j = 0; j < S; ++j) cb[i * S + j] /= sum + eps;
                }
            };

            columns();
            for (size_t it = 1; it < cfg.hcIters; ++it) { rows(); columns(); }

            float* into = collapsed + t * H;
            std::fill(into, into + H, 0.0f);
            for (size_t n = 0; n < S; ++n) {
                const float* stream = x + t * width + n * H;
                for (size_t i = 0; i < H; ++i) into[i] += pre[n] * stream[i];
            }
        }
    }

    /*
        hcExpand(x, out, post, comb, count):
        - the other half. Stream n becomes the block's output scaled by
          post[n], plus every old stream m weighted by comb[m][n]. With one
          stream, post of one and comb of one, this is the plain residual add
    */
    void hcExpand(float* x, const float* out, const float* post, const float* comb,
                  size_t count) const {
        const size_t H = cfg.hidden, S = cfg.streams();
        std::vector<float> next(S * H);

        for (size_t t = 0; t < count; ++t) {
            float* streams = x + t * S * H;
            const float* po = post + t * S;
            const float* cb = comb + t * S * S;

            for (size_t n = 0; n < S; ++n) {
                float* into = &next[n * H];
                for (size_t i = 0; i < H; ++i) into[i] = po[n] * out[t * H + i];
                for (size_t m = 0; m < S; ++m) {
                    const float w = cb[m * S + n];
                    const float* stream = streams + m * H;
                    for (size_t i = 0; i < H; ++i) into[i] += w * stream[i];
                }
            }
            std::copy(next.begin(), next.end(), streams);
        }
    }


    /* each hidden-wide group of a stream-wide row normalised on its own,
       with Qwen's (1 + w) */
    void groupNorm(const float* x, const Tensor<float>& w, float* out) const {
        const size_t H = cfg.hidden;
        for (size_t n = 0; n < cfg.streams(); ++n)
            rmsNormRow(x + n * H, w.ptr + n * H, out + n * H, H, cfg.normEps, 1.0f);
    }

    /*
        gatedCollapse(x, g, count, out, inject):
        - Qwen4's way into a block. The streams are normalised one by one;
          a bottleneck turns them into a sigmoid gate for every value
              gate = sigmoid(up(silu(down(normed) / S)))
          and the block's input is the mean over streams of gate * normed.
          With inject given, it also receives each stream's share of the
          block's output, 2 * sigmoid(inject(normed) / S), for gatedExpand
    */
    void gatedCollapse(const float* x, const GatedResidual& g, size_t count,
                       float* out, float* inject) const {
        const size_t H = cfg.hidden, S = cfg.streams(), W = S * H, R = cfg.hcRank;
        const float invS = 1.0f / static_cast<float>(S);
        std::vector<float> normed(count * W), low(count * R), gate(count * W);

        for (size_t t = 0; t < count; ++t) groupNorm(x + t * W, g.norm, &normed[t * W]);
        apply(normed.data(), g.down, low.data(), count);
        for (float& v : low) v = siluOf(v * invS);
        apply(low.data(), g.up, gate.data(), count);

        for (size_t t = 0; t < count; ++t) {
            float* into = out + t * H;
            std::fill(into, into + H, 0.0f);
            for (size_t n = 0; n < S; ++n)
                for (size_t i = 0; i < H; ++i) {
                    const size_t at = t * W + n * H + i;
                    into[i] += sigmoidOf(gate[at]) * normed[at];
                }
            for (size_t i = 0; i < H; ++i) into[i] *= invS;
        }

        if (inject) {
            apply(normed.data(), g.inject, inject, count);
            for (size_t i = 0; i < count * S; ++i) inject[i] = 2.0f * sigmoidOf(inject[i] * invS);
        }
    }

    /* and back out: every stream keeps what it had, plus its share of out */
    void gatedExpand(float* x, const float* out, const float* inject, size_t count) const {
        const size_t H = cfg.hidden, S = cfg.streams();
        for (size_t t = 0; t < count; ++t)
            for (size_t n = 0; n < S; ++n) {
                const float w = inject[t * S + n];
                float* stream = x + (t * S + n) * H;
                for (size_t i = 0; i < H; ++i) stream[i] += w * out[t * H + i];
            }
    }

    /*
        perLayerEmbedding(x, L, layer, count, startPos, cache):
        - Qwen4's per-layer embedding, added into every stream before the
          layer runs.
        - each position's n-grams: the token, and the ones before it back to
          the last end-of-sequence (positions before that, or before the
          start, read as eos). A 2-gram hashes as t0*m0 ^ t1*m1 and a 3-gram
          adds ^ t2*m2; each hash, mod a head's prime size plus its offset,
          is a row of the table, and the 16 rows read make one vector
        - that vector gives a value shared by all streams and a key per
          stream. A stream's gate is its normalised self dotted with its key,
          over sqrt(hidden), square-rooted keeping the sign, then sigmoid;
          the gated values are normalised and run through a depthwise causal
          convolution dilated by the n-gram size, and the update is the gated
          values plus that convolution
    */
    void perLayerEmbedding(float* x, const LocalLayer& L, size_t layer, size_t count,
                           size_t startPos, LocalCache& cache,
                           const std::string& tag, LocalTrace* trace) const {
        const PerLayerEmbedding& P = *L.ple;
        const size_t H = cfg.hidden, S = cfg.streams(), W = S * H, E = cfg.pleDim;
        const size_t N = cfg.ngramSize, per = cfg.headsPerNgram;
        const size_t K = cfg.pleConvKernel, dil = cfg.ngramSize, D = (K - 1) * dil;
        const uint64_t eos = cfg.eosToken;

        std::vector<float> emb(count * E, 0.0f);
        std::vector<uint64_t> shifted(N);
        for (size_t t = 0; t < count; ++t) {
            const size_t pos = startPos + t;
            shifted[0] = cache.tokens[pos];
            bool open = true;               // no eos met yet, going back
            for (size_t back = 1; back < N; ++back) {
                if (back > 1 && pos + 1 >= back && cache.tokens[pos - back + 1] == eos) open = false;
                shifted[back] = (open && pos >= back) ? cache.tokens[pos - back] : eos;
            }

            for (size_t n = 2; n <= N; ++n) {
                uint64_t mixed = shifted[0] * P.multipliers[0];
                for (size_t j = 1; j < n; ++j) mixed ^= shifted[j] * P.multipliers[j];
                for (size_t k = 0; k < per; ++k) {
                    const size_t head = (n - 2) * per + k;
                    const uint64_t row = mixed % P.sizes[head] + P.offsets[head];
                    float* into = &emb[t * E + head * P.headDim];
                    const size_t shard = static_cast<size_t>(row / P.rowsPerShard);
                    if (!weights.readRow(P.tables[shard], static_cast<size_t>(row % P.rowsPerShard), into))
                        std::fill(into, into + P.headDim, 0.0f);
                }
            }
        }

        std::vector<float> key(count * W), value(count * H), query(W);
        std::vector<float> gated(count * W), normed(count * W);
        apply(emb.data(), P.key, key.data(), count);
        apply(emb.data(), P.value, value.data(), count);

        const float invSqrtH = 1.0f / std::sqrt(static_cast<float>(H));
        for (size_t t = 0; t < count; ++t) {
            float* kt = &key[t * W];
            groupNorm(kt, P.normKey, kt);
            groupNorm(x + t * W, P.normQuery, query.data());
            for (size_t n = 0; n < S; ++n) {
                float g = kernels::dot(kt + n * H, &query[n * H], H) * invSqrtH;
                const float sign = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
                g = sigmoidOf(std::sqrt(std::max(std::fabs(g), 1e-6f)) * sign);
                for (size_t i = 0; i < H; ++i) gated[t * W + n * H + i] = g * value[t * H + i];
            }
            groupNorm(&gated[t * W], P.normConv, &normed[t * W]);
        }

        /* the convolution reads the last D normalised inputs before this
           call (the window) followed by this call's own */
        std::vector<float>& window = cache.pleWindow[layer];
        const auto input = [&](size_t index, size_t c) -> float {
            return index < D ? window[index * W + c] : normed[(index - D) * W + c];
        };
        std::vector<float> update(count * W);
        for (size_t t = 0; t < count; ++t)
            for (size_t c = 0; c < W; ++c) {
                float sum = 0.0f;
                for (size_t k = 0; k < K; ++k)
                    sum += P.conv.ptr[c * K + k] * input(t + D - (K - 1 - k) * dil, c);
                update[t * W + c] = gated[t * W + c] + siluOf(sum);
            }

        std::vector<float> next(D * W);
        for (size_t r = 0; r < D; ++r)
            for (size_t c = 0; c < W; ++c) next[r * W + c] = input(count + r, c);
        window.swap(next);

        for (size_t i = 0; i < count * W; ++i) x[i] += update[i];
        if (trace) trace->add(tag + "ple", update.data(), count * W);
    }


    /* SwiGLU's product, with the clamp some models put on both inputs */
    float swiglu(float gate, float up) const {
        if (cfg.swigluLimit > 0.0f) {
            gate = std::min(gate, cfg.swigluLimit);
            up   = std::clamp(up, -cfg.swigluLimit, cfg.swigluLimit);
        }
        return activation(gate) * up;
    }


    /*
        moeBlock(h, L, count, out):
        - the feed forward as a bank of small experts. A router scores every
          one of them, the best few run, and their outputs are summed in
          proportion to those scores. One shared expert runs for every token
          regardless and is added on top, scaled by a gate of its own.
        - the softmax is taken over ALL the experts and the top few picked
          from the result - NOT the top few logits softmaxed among
          themselves. The denominators differ, so the two give different
          weights even though the same experts are chosen.
        - the weights are what makes this model 80B and the ten experts are
          what makes it behave like a 3B one: the parameters sit on the bus,
          and only the ones a token actually asked for are ever read.
    */
    /*
        rowDot(W, row, x):
        - one output of x @ W^T, whatever form W is held in. The fused expert
          path below works a row range at a time across several matrices,
          which none of the whole-matrix kernels can be asked to do
    */
    static float rowDot(const Weight& W, size_t row, const float* x,
                        const quant::ActivationView* xq = nullptr) {
        const size_t K = W.inDim;
        float v;
        if (W.isFP8()) {
            v = W.f8.dotRow(x, row);
        } else if (W.isQuant() && xq) {
            v = quant::dotQuantRow(*xq, W.q, row);
        } else if (W.isQuant()) {
            v = quant::dotFloatRow(x, W.q, row);
        } else if (W.isBF16()) {
            v = kernels::dotBF16(x, W.bf16.ptr + row * K, K);
        } else {
            v = kernels::dot(x, W.f32.ptr + row * K, K);
        }
        return W.hasBias() ? v + W.bias.ptr[row] : v;
    }

    /*
        decodeExperts(h, L, chosen, share, out):
        - one token's feed forward across EVERY thread. Handing each thread a
          whole expert, as this used to, kept exactly as many threads busy as
          experts were chosen - eight of them on GLM-5.3, whatever the
          machine - while the rest of a large server waited.
        - instead each thread takes the same slice of rows of every expert
          the token chose, shared expert included: first gate and up, then
          down. Its slice of down's rows is also its slice of the OUTPUT, so
          it can sum every expert's contribution for those rows by itself,
          with nothing to reduce afterwards. Two dispatches per layer.
        - the slices are the ones the ordinary matmul gives each thread, so a
          thread reads the rows the loader placed in its own NUMA node
    */
    void decodeExperts(const float* h, const LocalLayer& L, const std::vector<size_t>& chosen,
                       const std::vector<float>& share, float* out) const {
        const size_t H = cfg.hidden;

        struct Part { const Expert* expert; float weight; size_t width, offset; };
        std::vector<Part> parts;
        size_t total = 0;

        const auto add = [&](const Expert& e, float weight) {
            parts.push_back({&e, weight, e.gate.outDim, total});
            total += e.gate.outDim;
        };
        for (size_t j = 0; j < chosen.size(); ++j) add(L.experts[chosen[j]], share[j]);

        if (L.shared.gate.valid()) {
            float gate = 1.0f;
            if (L.sharedScale.valid()) {
                apply(h, L.sharedScale, &gate, 1, false);
                gate = sigmoidOf(gate);
            }
            add(L.shared, gate);
        }

        std::vector<float> act(total);
        kernels::Pool& pool = kernels::Pool::instance();
        const size_t threads = pool.size();

        /* Q8 / Q4 experts take their inputs in int8, quantised once here
           rather than once per row by every thread */
        bool integer = H % quant::BLOCK == 0;
        for (const Part& p : parts)
            integer = integer && p.expert->gate.isQuant() && p.expert->down.isQuant()
                              && p.width % quant::BLOCK == 0;

        quant::Activations hq, actq;
        if (integer) hq.quantize(h, 1, H);
        const quant::ActivationView hv = integer ? hq.row(0) : quant::ActivationView{};

        pool.run(threads, [&](size_t begin, size_t end) {
            for (size_t k = begin; k < end; ++k)
                for (const Part& p : parts) {
                    const auto [r0, r1] = kernels::Pool::slice(p.width, k, threads);
                    for (size_t r = r0; r < r1; ++r)
                        act[p.offset + r] = swiglu(rowDot(p.expert->gate, r, h, integer ? &hv : nullptr),
                                                   rowDot(p.expert->up,   r, h, integer ? &hv : nullptr));
                }
        });

        if (integer) actq.quantize(act.data(), 1, total);

        pool.run(threads, [&](size_t begin, size_t end) {
            for (size_t k = begin; k < end; ++k) {
                const auto [r0, r1] = kernels::Pool::slice(H, k, threads);
                for (size_t r = r0; r < r1; ++r) {
                    float sum = 0.0f;
                    for (const Part& p : parts) {
                        /* each part's slice of the int8 copy starts on a
                           block boundary, since every width is whole blocks */
                        const quant::ActivationView pv = integer
                            ? quant::ActivationView{actq.q.data() + p.offset,
                                                    actq.s.data() + p.offset / quant::BLOCK}
                            : quant::ActivationView{};
                        sum += p.weight * rowDot(p.expert->down, r, &act[p.offset],
                                                 integer ? &pv : nullptr);
                    }
                    out[r] = sum;
                }
            }
        });
    }


    void moeBlock(const float* h, const LocalLayer& L, size_t count,
                  float* out, const std::string& tag, LocalTrace* trace) const {
        const size_t H = cfg.hidden;
        const size_t E = cfg.numExperts;
        const size_t K = cfg.expertsPerToken;
        const size_t M = cfg.moeIntermediate;

        /* one token on the CPU takes the fused path at the bottom, which
           runs the shared expert along with the routed ones */
        /* reads rows of the host copies, so every expert must have one -
           the first being on the host does not make the rest so once a
           load has streamed part of a layer */
        const auto onHost = [](const Expert& e) {
            return !e.gate.onDevice() && !e.up.onDevice() && !e.down.onDevice();
        };
        bool fused = count == 1 && !L.experts.empty() && onHost(L.shared);
        for (size_t e = 0; fused && e < L.experts.size(); ++e) fused = onHost(L.experts[e]);

        /*
            ---- the shared expert, which every token pays for ----------------
            Qwen3-Next has one; Qwen3-MoE does not. The routed experts below
            ACCUMULATE into `out`, so when there is no shared expert to write
            it first it has to be zeroed here, or the sum starts from whatever
            the buffer held last. GLM's is added in as it is, with no gate
        */
        if (fused) {
            // written in full below
        } else if (L.shared.gate.valid()) {
            const size_t S = L.shared.gate.outDim;
            std::vector<float> sg(count * S), su(count * S), scale(count);

            apply(h, L.shared.gate, sg.data(), count);
            apply(h, L.shared.up,   su.data(), count);
            for (size_t i = 0; i < count * S; ++i) sg[i] = swiglu(sg[i], su[i]);
            apply(sg.data(), L.shared.down, out, count);

            if (L.sharedScale.valid()) {
                apply(h, L.sharedScale, scale.data(), count);
                for (size_t t = 0; t < count; ++t) {
                    const float g = sigmoidOf(scale[t]);
                    for (size_t i = 0; i < H; ++i) out[t * H + i] *= g;
                }
            }
            if (trace) trace->add(tag + "shared", out, count * H);
        } else {
            std::fill(out, out + count * H, 0.0f);
        }

        /* ---- route ------------------------------------------------------ */
        std::vector<float>  logits(count * E);
        std::vector<size_t> chosen(count * K);
        std::vector<float>  share(count * K);
        std::vector<size_t> order(E);

        apply(h, L.router, logits.data(), count);

        std::vector<float> choice(E);

        for (size_t t = 0; t < count; ++t) {
            float* row = &logits[t * E];

            if (cfg.sigmoidRouter) {
                /*
                    Each expert scored on its own, by a sigmoid. The bias is
                    added only to decide WHICH experts run - it is how the
                    load is kept balanced without a loss term - and the
                    weights they then get are the unbiased scores
                */
                for (size_t e = 0; e < E; ++e) {
                    row[e] = sigmoidOf(row[e]);
                    choice[e] = row[e] + (L.routerBias.storage ? L.routerBias.ptr[e] : 0.0f);
                }

                /* confine the choice to the best groups first, each group
                   rated by the sum of its two best experts */
                const size_t G = cfg.expertGroups;
                if (G > 1 && E % G == 0 && cfg.groupsPerToken < G) {
                    const size_t per = E / G;
                    std::vector<float>  rating(G);
                    std::vector<size_t> groups(G);
                    for (size_t g = 0; g < G; ++g) {
                        float first = -1e30f, second = -1e30f;
                        for (size_t e = g * per; e < (g + 1) * per; ++e) {
                            if (choice[e] > first) { second = first; first = choice[e]; }
                            else if (choice[e] > second) second = choice[e];
                        }
                        rating[g] = first + second;
                        groups[g] = g;
                    }
                    std::nth_element(groups.begin(), groups.begin() + static_cast<long>(cfg.groupsPerToken),
                                     groups.end(), [&](size_t a, size_t b) { return rating[a] > rating[b]; });
                    for (size_t i = cfg.groupsPerToken; i < G; ++i)
                        for (size_t e = groups[i] * per; e < (groups[i] + 1) * per; ++e)
                            choice[e] = -1e30f;
                }
            } else {
                float best = -1e30f;
                for (size_t e = 0; e < E; ++e) best = std::max(best, row[e]);

                float sum = 0.0f;
                for (size_t e = 0; e < E; ++e) { row[e] = std::exp(row[e] - best); sum += row[e]; }

                const float inv = 1.0f / sum;
                for (size_t e = 0; e < E; ++e) { row[e] *= inv; choice[e] = row[e]; }
            }

            /* ten out of five hundred: a selection pass, not a sort */
            for (size_t e = 0; e < E; ++e) order[e] = e;
            std::nth_element(order.begin(), order.begin() + static_cast<long>(K), order.end(),
                             [&](size_t x, size_t y) { return choice[x] > choice[y]; });

            float total = 0.0f;
            for (size_t j = 0; j < K; ++j) {
                chosen[t * K + j] = order[j];
                share[t * K + j]  = row[order[j]];
                total += share[t * K + j];
            }

            /* the chosen few carry only part of the distribution, so they
               are rescaled to sum to one rather than to whatever they got.
               The 1e-20 is the reference's, there for an all-zero sigmoid */
            if (cfg.normTopK && total > 0.0f) {
                const float invTotal = 1.0f / (total + (cfg.sigmoidRouter ? 1e-20f : 0.0f));
                for (size_t j = 0; j < K; ++j) share[t * K + j] *= invTotal;
            }

            for (size_t j = 0; j < K; ++j) share[t * K + j] *= cfg.routedScaling;
        }

        /*
            Run each expert once over every token that chose it, rather than
            once per token. At decode there is one token and this is a plain
            mat-vec either way; across a prompt it is the difference between
            reading an expert's weights once and reading them once per token
            that wanted it.
        */
        std::vector<size_t> tally(E, 0);
        for (size_t i = 0; i < count * K; ++i) tally[chosen[i]]++;

        std::vector<size_t> start(E + 1, 0);
        for (size_t e = 0; e < E; ++e) start[e + 1] = start[e] + tally[e];

        std::vector<size_t> fill(start.begin(), start.end() - 1);
        std::vector<size_t> slots(count * K);
        for (size_t i = 0; i < count * K; ++i) slots[fill[chosen[i]]++] = i;

        std::vector<size_t> active;
        active.reserve(E);
        for (size_t e = 0; e < E; ++e) if (tally[e]) active.push_back(e);

        /* one expert, start to finish, writing its share into `into` */
        const auto runExpert = [&](size_t which, float* into, bool threaded) {
            const size_t e = active[which];
            const size_t n = tally[e];

            std::vector<float> xg(n * H), eg(n * M), eu(n * M), eo(n * H);

            for (size_t r = 0; r < n; ++r) {
                const size_t t = slots[start[e] + r] / K;
                std::copy(h + t * H, h + t * H + H, &xg[r * H]);
            }

            apply(xg.data(), L.experts[e].gate, eg.data(), n, threaded);
            apply(xg.data(), L.experts[e].up,   eu.data(), n, threaded);
            for (size_t i = 0; i < n * M; ++i) eg[i] = swiglu(eg[i], eu[i]);
            apply(eg.data(), L.experts[e].down, eo.data(), n, threaded);

            for (size_t r = 0; r < n; ++r) {
                const size_t slot = slots[start[e] + r];
                const size_t t = slot / K;
                const float  w = share[slot];
                for (size_t i = 0; i < H; ++i) into[t * H + i] += w * eo[r * H + i];
            }
        };

        if (fused) {
            decodeExperts(h, L, chosen, share, out);
        } else {
            /* Prefilling: every expert has many rows to do, so there is
               ample work inside each matmul and one accumulator will do */
            for (size_t i = 0; i < active.size(); ++i) runExpert(i, out, true);
        }

        if (trace) trace->add(tag + "mlpout", out, count * H);
    }


    bool residentDecode(const float* embedding, LocalCache& cache, size_t position, float* logits) const {
        if (cache.device && (cache.deviceOwner != this || cache.deviceEpoch != deviceEpoch)) cache.syncDevice();
        if (cache.device) {
            aigpu_dense_decode(cache.device.get(), embedding, logits, uint32_t(position));
            cache.length = position + 1;
            return true;
        }
        if (!lmHead.onDevice() || cache.deviceDisabled || !aigpu_dense_supported() || cfg.streams() != 1 ||
            cfg.isMoE() || cfg.swigluLimit != 0 || spec.norm != NormKind::RMSNorm ||
            spec.pos != PosKind::RoPE || spec.mlp != MLPKind::SwiGLU || spec.act != ActKind::SiLU ||
            spec.normWeightOffset != 0 || spec.attnOutputGate || cfg.headDim % 4 ||
            !cfg.rotaryDims() || position != cache.length || position >= cache.capacity ||
            cache.capacity > UINT32_MAX || cfg.hidden > UINT32_MAX || cfg.intermediate > UINT32_MAX ||
            !lmHead.onDevice() || lmHead.hasBias() || finalNormBias.ptr != nullptr) return false;
        const auto supported = [](const Weight& w) {
            return w.onDevice() && w.inDim % 4 == 0 && w.inDim <= UINT32_MAX && w.outDim <= UINT32_MAX;
        };
        const auto descriptor = [](const Weight& w) {
            return AiGpuDenseWeight{w.dev->ptr(), w.devScales ? w.devScales->ptr() : nullptr,
                uint32_t(w.devType) - 1, uint32_t(w.inDim), uint32_t(w.outDim), w.bias.ptr};
        };
        if (!supported(lmHead)) return false;
        std::vector<AiGpuDenseLayer> description;
        for (const auto& l : layers) {
            if (l.mixer != MixerKind::Attention || l.moe || l.inputNormBias.ptr != nullptr || l.postAttnNormBias.ptr != nullptr) return false;
            for (const Weight* w : {&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down})
                if (!supported(*w)) return false;
            description.push_back({descriptor(l.q), descriptor(l.k), descriptor(l.v), descriptor(l.o),
                descriptor(l.gate), descriptor(l.up), descriptor(l.down), l.inputNorm.ptr, l.postAttnNorm.ptr,
                spec.qkNorm ? l.qNorm.ptr : nullptr, spec.qkNorm ? l.kNorm.ptr : nullptr,
                uint32_t(cfg.attentionWindow(description.size()))});
        }
        std::vector<const float*> keys, values;
        for (const auto& row : cache.keys) keys.push_back(row.data());
        for (const auto& row : cache.values) values.push_back(row.data());
        const AiGpuDenseConfig config{uint32_t(cfg.hidden), uint32_t(cfg.nLayer), uint32_t(cfg.nHead),
            uint32_t(cfg.nKVHead), uint32_t(cfg.headDim), uint32_t(cfg.intermediate), uint32_t(cache.capacity),
            uint32_t(cfg.rotaryDims()), uint32_t(cfg.vocab), cfg.normEps, cfg.ropeTheta, finalNorm.ptr, descriptor(lmHead),
            cfg.rotaryFrequencies.empty() ? nullptr : cfg.rotaryFrequencies.data()};
        void* context = aigpu_dense_create(&config, description.data(), keys.data(), values.data(), uint32_t(position));
        if (!context) { cache.deviceDisabled = true; return false; }
        cache.device = std::shared_ptr<void>(context, aigpu_dense_release);
        cache.deviceOwner = this; cache.deviceEpoch = deviceEpoch;
        cache.releaseHost(cfg.kvWidth());
        aigpu_dense_decode(context, embedding, logits, uint32_t(position));
        cache.length = position + 1;
        return true;
    }

    void forward(const size_t* ids, size_t count, size_t startPos,
                 LocalCache& cache, float* logitsOut, LocalTrace* trace = nullptr,
                 const LocalSplice* splice = nullptr) const {
        using ProfileClock = std::chrono::steady_clock;
        auto stamp = profile.enabled ? ProfileClock::now() : ProfileClock::time_point{};
        const auto mark = [&](LocalProfile::Stage stage) {
            if (!profile.enabled) return;
            const auto now = ProfileClock::now();
            profile.seconds[stage] += std::chrono::duration<double>(now - stamp).count();
            ++profile.calls[stage]; stamp = now;
        };
        const size_t H = cfg.hidden;

        /* every slot's rotary position, written before anything rotates by it */
        if (cache.ropePositions.size() < (startPos + count) * 3)
            cache.ropePositions.resize((startPos + count) * 3, 0);
        for (size_t t = 0; t < count; ++t) {
            int32_t* at = &cache.ropePositions[(startPos + t) * 3];
            if (splice && splice->positions)
                std::copy(splice->positions + t * 3, splice->positions + t * 3 + 3, at);
            else
                at[0] = at[1] = at[2] = static_cast<int32_t>(static_cast<long long>(startPos + t) + cache.ropeShift);
        }

        /* the resident decoder rotates by slot and knows nothing of either */
        if (count == 1 && !trace && lmHead.onDevice() && !splice && cache.ropeShift == 0) {
            std::vector<float> embedding(H);
            widenRow(embed, ids[0], embedding.data(), H);
            if (residentDecode(embedding.data(), cache, startPos, logitsOut)) { mark(LocalProfile::Resident); return; }
        }
        cache.syncDevice();

        /*
            With hyper-connections the residual is S streams per token rather
            than one, laid out [token][stream][hidden], and each half of a
            layer reads them collapsed and writes back through hcExpand.
            With S of one, x is the ordinary residual and both are skipped.
        */
        const size_t S = cfg.streams();
        const bool gatedStreams = S > 1 && cfg.hcRank > 0;     // Qwen4's kind, not GLM's
        std::vector<float> x(count * S * H), h(count * H), proj(count * H);
        std::vector<float> collapsed(S > 1 ? count * H : 0);
        std::vector<float> post(S > 1 ? count * S : 0), comb(S > 1 && !gatedStreams ? count * S * S : 0);

        /* the per-layer embedding hashes each position with those before it */
        if (cfg.hasPLE())
            for (size_t t = 0; t < count; ++t) cache.tokens[startPos + t] = ids[t];

        /* a mixture-of-experts layer sizes its own scratch per expert, so
           the dense feed-forward buffers are only wanted when some layer is
           dense - which in GLM's case is the first three */
        bool anyDense = spec.mlp != MLPKind::MoE;
        for (const LocalLayer& L : layers) anyDense = anyDense || !L.moe;
        const size_t ff = anyDense ? cfg.intermediate : 0;
        std::vector<float> gate(count * ff), up(count * ff);

        /* every stream starts as the same embedding */
        for (size_t t = 0; t < count; ++t) {
            float* first = &x[t * S * H];
            if (splice && splice->rows && splice->take && splice->take[t])
                std::copy(splice->rows + t * H, splice->rows + (t + 1) * H, first);
            else
                widenRow(embed, ids[t], first, H);
            for (size_t n = 1; n < S; ++n) std::copy(first, first + H, first + n * H);
        }

        /* learned absolute positions are simply added into the stream; RoPE
           instead rotates Q and K further down, and touches nothing here */
        if (spec.pos == PosKind::Learned)
            for (size_t t = 0; t < count; ++t)
                for (size_t i = 0; i < H; ++i)
                    x[t * H + i] += posEmbed.ptr[(startPos + t) * H + i];

        if (trace) trace->add("embed", x.data(), count * S * H);

        /* the indexer's choice, kept from one latent-attention layer to the
           next for the layers that share rather than run their own */
        std::vector<KeySelection> selection;

        for (size_t l = 0; l < cfg.nLayer; ++l) {
            const LocalLayer& L = layers[l];
            const std::string tag = expandName(spec.tracePrefix, l);

            if (L.ple) perLayerEmbedding(x.data(), L, l, count, startPos, cache, tag, trace);

            const float* in = x.data();
            if (gatedStreams) {
                gatedCollapse(x.data(), L.grAttn, count, collapsed.data(), post.data());
                in = collapsed.data();
            } else if (S > 1) {
                hcCollapse(x.data(), L.hcAttn, count, collapsed.data(), post.data(), comb.data());
                in = collapsed.data();
            }

            /* Qwen4 has no input norm: the gated residual normalised already */
            if (L.inputNorm.storage)
                for (size_t t = 0; t < count; ++t)
                    normRow(&in[t * H], L.inputNorm, L.inputNormBias, &h[t * H], H);
            else
                std::copy(in, in + count * H, h.begin());
            if (trace) trace->add(tag + "ln1", h.data(), count * H);

            /* the only place the layer kinds differ: everything either side
               of this - the norms, the residual, the feed forward - is
               identical whichever mixer sits in the middle */
            mark(LocalProfile::Other);
            switch (L.mixer) {
                case MixerKind::GatedDeltaNet:
                    gatedDeltaNetMixer(h.data(), L, l, count, cache, proj.data(), tag, trace);
                    break;
                case MixerKind::KimiDelta:
                    kimiDeltaMixer(h.data(), L, l, count, cache, proj.data(), tag, trace);
                    break;
                case MixerKind::LatentAttention:
                    latentAttentionMixer(h.data(), L, l, count, startPos, cache, selection,
                                         proj.data(), tag, trace);
                    break;
                default:
                    attentionMixer(h.data(), L, l, count, startPos, cache,
                                   proj.data(), tag, trace);
                    break;
            }

            mark(L.mixer == MixerKind::LatentAttention ? LocalProfile::Latent
                : L.mixer == MixerKind::KimiDelta || L.mixer == MixerKind::GatedDeltaNet ? LocalProfile::Delta
                : LocalProfile::Attention);
            if (gatedStreams)  gatedExpand(x.data(), proj.data(), post.data(), count);
            else if (S > 1)    hcExpand(x.data(), proj.data(), post.data(), comb.data(), count);
            else               for (size_t i = 0; i < count * H; ++i) x[i] += proj[i];
            if (trace) trace->add(tag + "res1", x.data(), count * S * H);

            in = x.data();
            if (gatedStreams) {
                gatedCollapse(x.data(), L.grFfn, count, collapsed.data(), post.data());
                in = collapsed.data();
            } else if (S > 1) {
                hcCollapse(x.data(), L.hcFfn, count, collapsed.data(), post.data(), comb.data());
                in = collapsed.data();
            }

            if (L.postAttnNorm.storage)
                for (size_t t = 0; t < count; ++t)
                    normRow(&in[t * H], L.postAttnNorm, L.postAttnNormBias, &h[t * H], H);
            else
                std::copy(in, in + count * H, h.begin());
            if (trace) trace->add(tag + "ln2", h.data(), count * H);

            mark(LocalProfile::Other);
            if (L.moe) {
                moeBlock(h.data(), L, count, proj.data(), tag, trace);
            } else {
                if (spec.mlp == MLPKind::SwiGLU || spec.mlp == MLPKind::MoE) {
                    apply(h.data(), L.gate, gate.data(), count);
                    apply(h.data(), L.up,   up.data(),   count);
                    for (size_t i = 0; i < count * cfg.intermediate; ++i)
                        gate[i] = swiglu(gate[i], up[i]);
                } else {
                    apply(h.data(), L.up, gate.data(), count);
                    if (trace) trace->add(tag + "fc", gate.data(), count * cfg.intermediate);
                    for (size_t i = 0; i < count * cfg.intermediate; ++i)
                        gate[i] = activation(gate[i]);
                    if (trace) trace->add(tag + "gelu", gate.data(), count * cfg.intermediate);
                }

                apply(gate.data(), L.down, proj.data(), count);
                if (trace) trace->add(tag + "mlpout", proj.data(), count * H);
            }

            mark(LocalProfile::MLP);
            if (gatedStreams)  gatedExpand(x.data(), proj.data(), post.data(), count);
            else if (S > 1)    hcExpand(x.data(), proj.data(), post.data(), comb.data(), count);
            else               for (size_t i = 0; i < count * H; ++i) x[i] += proj[i];
            if (trace) trace->add(tag + "res2", x.data(), count * S * H);
        }

        cache.length = startPos + count;

        /* the streams end as their plain mean, then the usual final norm -
           or, in Qwen4, collapsed by a last gated residual with no norm after */
        mark(LocalProfile::Other);
        std::vector<float> lastIn(H, 0.0f), last(H);
        const float* lastRow = &x[(count - 1) * S * H];
        if (gatedStreams)
            gatedCollapse(lastRow, grMixer, 1, lastIn.data(), nullptr);
        else
            for (size_t n = 0; n < S; ++n)
                for (size_t i = 0; i < H; ++i) lastIn[i] += lastRow[n * H + i] / static_cast<float>(S);

        if (finalNorm.storage) normRow(lastIn.data(), finalNorm, finalNormBias, last.data(), H);
        else                   last = lastIn;
        if (trace) trace->add(spec.traceFinalNorm, last.data(), H);

        Weight head = lmHead;
        head.outDim = cfg.vocab;
        head.inDim  = H;
        apply(last.data(), head, logitsOut, 1);
        mark(LocalProfile::Output);
        if (trace) trace->add("logits", logitsOut, cfg.vocab);
    }


    /* ===================================================================== //
        Sampling and chat
    // ===================================================================== */

    static size_t argmax(const float* row, size_t n) {
        size_t best = 0;
        for (size_t i = 1; i < n; ++i) if (row[i] > row[best]) best = i;
        return best;
    }

    static size_t sampleTopK(const float* row, size_t n, float temperature,
                             size_t topK, math::random::Random& rng) {
        if (temperature <= 0.0f || topK <= 1) return argmax(row, n);

        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = i;

        const size_t keep = std::min(topK, n);
        std::partial_sort(order.begin(), order.begin() + static_cast<long>(keep), order.end(),
                          [row](size_t a, size_t b) { return row[a] > row[b]; });
        order.resize(keep);

        const float best = row[order[0]] / temperature;
        std::vector<float> probs(keep);
        float total = 0.0f;
        for (size_t i = 0; i < keep; ++i) {
            probs[i] = std::exp(row[order[i]] / temperature - best);
            total += probs[i];
        }

        float pick = static_cast<float>(rng.randDouble(0.0, 1.0)) * total;
        for (size_t i = 0; i < keep; ++i) {
            pick -= probs[i];
            if (pick <= 0.0f) return order[i];
        }
        return order.back();
    }

    /*
        Instruction-tuned models do not agree on how a turn is marked, and
        feeding one the wrong markers produces text that looks almost right
        while quietly drifting. The format is detected from which special
        tokens the vocabulary actually contains rather than assumed.
    */
    enum class ChatFormat {
        None,           // a base model: prompt it as plain text
        ChatML,         // <|im_start|>role\n ... <|im_end|>
        ChatMLSep,      // the same but with <|im_sep|> between role and content
        MistralInst,    // [INST] ... [/INST]
        GLM             // [gMASK]<sop> <|system|> ... <|user|> ... <|assistant|>
    };

    ChatFormat chatFormat() const {
        if (tokenizer.hasSpecial("[gMASK]") && tokenizer.hasSpecial("<|assistant|>"))
            return ChatFormat::GLM;
        if (tokenizer.hasSpecial("[INST]"))       return ChatFormat::MistralInst;
        if (tokenizer.hasSpecial("<|im_sep|>"))   return ChatFormat::ChatMLSep;
        if (tokenizer.hasSpecial("<|im_start|>")) return ChatFormat::ChatML;
        return ChatFormat::None;
    }

    const char* chatFormatName() const {
        switch (chatFormat()) {
            case ChatFormat::GLM:         return "GLM";
            case ChatFormat::MistralInst: return "[INST]";
            case ChatFormat::ChatMLSep:   return "ChatML+sep";
            case ChatFormat::ChatML:      return "ChatML";
            default:                      return "none (base model)";
        }
    }

    bool hasChatTemplate() const { return chatFormat() != ChatFormat::None; }

    /*
        chatPrompt(user, thinking, system):
        - `system` is emitted only when it is non-empty, and belongs to the
          START of a conversation. A follow-up turn appended to a live cache
          must not repeat it: the earlier turns are already in the KV cache
          and re-rendering them would put the whole preamble in twice.
        - it is worth having at all because an instruct model trained on
          agentic traces will otherwise reach for tools it does not have.
          Ask one of those to write a program and it answers by listing the
          directory and opening package.json, which is not a malfunction -
          it is the behaviour it was taught, applied to a prompt that never
          said there is no repository and no tools to call
    */
    /*
        start: whether this prompt opens the sequence. Most formats put
        nothing there that the system prompt does not already cover, but
        GLM's [gMASK]<sop> belongs once at the very beginning and must not
        reappear in a follow-up appended to a live cache.
    */
    std::string chatPrompt(const std::string& user, bool thinking = false,
                           const std::string& system = {}, bool start = true) const {
        switch (chatFormat()) {
            case ChatFormat::GLM: {
                /*
                    What the official template renders. Its preamble names a
                    reasoning effort, Max unless asked otherwise, and the
                    generation prompt always opens a <think> block. With
                    thinking off this asks for Low and hands over the block
                    already closed - the same empty "<think></think>" the
                    template writes into earlier turns that did no reasoning
                */
                std::string prompt;
                if (start)
                    prompt += std::string("[gMASK]<sop><|system|>Reasoning Effort: ")
                            + (thinking ? "Max" : "Low");
                if (!system.empty()) prompt += "<|system|>" + system;
                prompt += "<|user|>" + user + "<|assistant|>";
                prompt += thinking ? "<think>" : "<think></think>";
                return prompt;
            }

            case ChatFormat::MistralInst:
                /* the format has no system role, and the convention is to
                   put it at the top of the first instruction block */
                return "[INST] " + (system.empty() ? "" : system + "\n\n")
                     + user + " [/INST]";

            case ChatFormat::ChatMLSep:
                // Phi-4 separates the role from the content with a token
                // rather than a newline
                return (system.empty() ? ""
                        : "<|im_start|>system<|im_sep|>" + system + "<|im_end|>")
                     + "<|im_start|>user<|im_sep|>" + user
                     + "<|im_end|><|im_start|>assistant<|im_sep|>";

            case ChatFormat::ChatML: {
                std::string prompt =
                    (system.empty() ? "" : "<|im_start|>system\n" + system + "<|im_end|>\n")
                    + "<|im_start|>user\n" + user
                    + "<|im_end|>\n<|im_start|>assistant\n";

                /*
                    An already-closed <think> block is how a reasoning model
                    is told to skip its scratchpad; an open one is how it is
                    invited to use it. Both are what the official template
                    emits - it writes "<think>\n\n</think>\n\n" when
                    thinking is off and "<think>\n" when it is on, so the
                    model always finds the tag already opened for it either
                    way.

                    A model without those tokens has never seen them, so
                    emitting the text anyway just puts stray tokens in front
                    of the answer.
                */
                if (usesThinkBlock())
                    prompt += thinking ? "<think>\n" : "<think>\n\n</think>\n\n";

                return prompt;
            }

            default:
                return user;
        }
    }

    bool isStop(size_t id) const {
        for (size_t s : stopIds) if (id == s) return true;

        static const char* ENDS[] = {"<|im_end|>", "<|endoftext|>", "</s>", "<|end|>"};
        for (const char* e : ENDS)
            if (tokenizer.hasSpecial(e) && id == tokenizer.idFor(e)) return true;
        return false;
    }
};

} // !namespace ai
