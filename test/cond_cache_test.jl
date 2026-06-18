# Regression + correctness tests for the inference-only cond_cache added to
# AdaConditionalTransformer. The golden logits were captured from the pre-change
# (HEAD) code path; see test/gen_cond_cache_golden.jl for how to regenerate them.
using Serialization
include(joinpath(@__DIR__, "cond_cache_common.jl"))

@testset "AdaConditionalTransformer cond_cache" begin
    model = cc_build_model()
    tp, td, conds = cc_tokens_prefill(), cc_tokens_decode(), cc_conditionals()

    @testset "regression vs pre-cond_cache golden" begin
        # Regenerate with: julia --project=. test/gen_cond_cache_golden.jl (under HEAD).
        @test isfile(CC_GOLDEN_PATH)
        golden = deserialize(CC_GOLDEN_PATH)
        logits = cc_forward_plain(model, tp, conds)        # plain forward, no cond_cache
        @test size(logits) == size(golden)
        println("[cond_cache] regression max abs diff = ", maximum(abs.(logits .- golden)))
        @test logits == golden
    end

    @testset "cache populate-then-reuse == no-cache" begin
        # Cached run: one shared cond_cache Ref across a prefill + a decode step, with
        # kv caches carrying attention state between them. The prefill populates the
        # cond_cache; the decode step reuses it.
        cond_cache = Ref{Any}()
        kv = kv_cache(model, CC_MAXSEQ, 1)
        lp_cached = model(tp, conds; conditional_mask_gen = cc_mask_gen,
                          caches = kv, cond_cache = cond_cache, mask = Jjama3.causal_mask)
        @test isassigned(cond_cache)                       # prefill populated the cache
        ld_cached = model(td, conds; conditional_mask_gen = cc_mask_gen,
                          caches = kv, cond_cache = cond_cache)

        # Reference run: no cond_cache, fresh kv caches, identical inputs.
        kv_ref = kv_cache(model, CC_MAXSEQ, 1)
        lp_ref = model(tp, conds; conditional_mask_gen = cc_mask_gen,
                       caches = kv_ref, mask = Jjama3.causal_mask)
        ld_ref = model(td, conds; conditional_mask_gen = cc_mask_gen, caches = kv_ref)

        println("[cond_cache] prefill max abs diff = ", maximum(abs.(lp_cached .- lp_ref)))
        println("[cond_cache] decode  max abs diff = ", maximum(abs.(ld_cached .- ld_ref)))
        @test lp_cached == lp_ref
        @test ld_cached == ld_ref
    end
end
