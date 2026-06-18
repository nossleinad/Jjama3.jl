# One-off golden generator. Run under the PRE-cond_cache source (git stash the tracked
# src changes first) to capture reference logits from the old code path:
#
#   git stash                                  # revert src/ to HEAD (pre-cond_cache)
#   julia --project=. test/gen_cond_cache_golden.jl
#   git stash pop                              # restore the cond_cache changes
#
# Writes a tiny serialized logits array next to this file (cond_cache_golden.jls).
using Jjama3
using Serialization
include(joinpath(@__DIR__, "cond_cache_common.jl"))

model  = cc_build_model()
logits = cc_forward_plain(model, cc_tokens_prefill(), cc_conditionals())
serialize(CC_GOLDEN_PATH, collect(logits))
println("Wrote golden logits ", size(logits), " to ", CC_GOLDEN_PATH)
