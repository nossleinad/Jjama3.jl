# Shared, dependency-free setup for the cond_cache regression/correctness tests.
# Used by BOTH the golden generator (run under the pre-cond_cache HEAD via git stash)
# and the test itself, so the seeded model + fixed inputs are byte-identical across
# both runs. Touches only the public AdaConditionalTransformer constructor + Flux
# Dense, neither of which is affected by the cond_cache changes.
using Random

const CC_VOCAB    = 16
const CC_DIM      = 32
const CC_NLAYERS  = 2
const CC_NHEADS   = 4
const CC_NKVHEADS = 2
const CC_MAXSEQ   = 64
const CC_FF       = 64
const CC_CONDDIM  = 8
const CC_SEED     = 20260617

# Seed BEFORE constructing: Dense inits draw from the global RNG, so a fixed seed +
# fixed construction order make the weights reproducible across runs.
function cc_build_model()
    Random.seed!(CC_SEED)
    cond_embeddings = (
        Jjama3.Dense(3 => CC_CONDDIM),   # conditional 1: 3-dim feature vector
        Jjama3.Dense(5 => CC_CONDDIM),   # conditional 2: 5-dim feature vector
    )
    return AdaConditionalTransformer(
        cond_embeddings,
        CC_VOCAB, CC_DIM, CC_NLAYERS, CC_NHEADS, CC_NKVHEADS, CC_MAXSEQ, CC_FF;
        cond_dim = CC_CONDDIM, adaln_with_gates = true,
    )
end

# Fixed inputs. tokens_prefill exercises a multi-token forward; tokens_decode is a
# single decode step. conditionals are held FIXED across prefill/decode (the cache
# stores cond + AdaLN params, which depend only on conditionals).
cc_tokens_prefill() = reshape(Int[2, 5, 9, 3, 14, 7, 1, 11], :, 1)   # (8, 1)
cc_tokens_decode()  = reshape(Int[6], :, 1)                          # (1, 1)
cc_conditionals()   = (
    reshape(Float32[0.5, -1.2, 0.3], 3, 1),
    reshape(Float32[1.0, 0.0, -0.7, 2.0, -0.4], 5, 1),
)

# Representative mask: spans the unconditioned (0) -> conditioned (1) regions over a
# multi-token sequence; a single decode token is treated as conditioned so the cached
# cond/AdaLN params actually affect its logits.
function cc_mask_gen(tokens, conditional_list)
    seq, batch = size(tokens)
    ncond = length(conditional_list)
    m = zeros(Int, seq, batch, ncond)
    if seq == 1
        m .= 1
    else
        m[cld(seq, 2) + 1:end, :, :] .= 1
    end
    return m
end

# Canonical plain forward (no cond_cache, no kv cache) used for the golden capture
# and the regression assertion.
cc_forward_plain(model, tokens, conds) =
    model(tokens, conds; conditional_list = 1:length(conds), conditional_mask_gen = cc_mask_gen)

const CC_GOLDEN_PATH = joinpath(@__DIR__, "cond_cache_golden.jls")
