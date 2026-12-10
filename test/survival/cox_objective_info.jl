module TestCoxObjectiveInfo

using Test, OptimizationProblems, LinearAlgebra

# Deck example, already sorted by time
resp = [
    (8.0, true), (12.0, true), (18.0, true), (20.0, false),
    (24.0, false), (30.0, true), (36.0, false), (45.0, true)
]
X = [5.0 2.0; 10.0 5.0; 15.0 4.0; 15.0 6.0; 20.0 7.0; 20.0 9.0; 25.0 10.0; 25.0 12.0]
x0 = [-0.05, -0.10]

function fobj(p, x)
    store = OptimizationProblems.allocate(p)
    OptimizationProblems.obj!(p, store=store, x=x)
    return store[:obj]
end

function fgrad(p, x)
    store = OptimizationProblems.allocate(p)
    OptimizationProblems.grad!(p, store=store, x=x)
    return store[:grad]
end

@testset "Cox Regression: Objective Information" begin

    p = CoxRegression(resp=resp, feat=X)

    @testset "Allocate" begin
        store = OptimizationProblems.allocate(p, hess=true, residual=true)
        @test store[:obj] == 0.0
        @test store[:grad] == zeros(2)
        @test store[:hess] == zeros(2, 2)
        @test store[:residual] == zeros(8)
        @test !haskey(store, :weights)
        @test !haskey(store, :jacobian)
        @test typeof(OptimizationProblems.allocate(p, type=Float32)[:grad]) ==
            Vector{Float32}
    end

    @testset "Objective" begin
        # Deck example: negative log partial likelihood is about 4.648
        @test isapprox(fobj(p, x0), 4.648211441105779, rtol=1e-8)

        # x = 0: every weight is 1, so S is the number of orders still waiting
        @test isapprox(fobj(p, zeros(2)), sum(log.([8, 7, 6, 3, 1])), rtol=1e-10)

        # reset = false accumulates
        store = OptimizationProblems.allocate(p)
        OptimizationProblems.obj!(p, store=store, x=x0)
        OptimizationProblems.obj!(p, store=store, x=x0, reset=false)
        @test isapprox(store[:obj], 2 * 4.648211441105779, rtol=1e-8)
        OptimizationProblems.obj!(p, store=store, x=x0)
        @test isapprox(store[:obj], 4.648211441105779, rtol=1e-8)
    end

    @testset "Ties (Breslow)" begin
        # Two observed events tied at time 1, both with S = 2, x = 0
        tied = CoxRegression(
            resp=[(1.0, true), (1.0, true)], feat=reshape([1.0, 2.0], 2, 1)
        )
        @test isapprox(fobj(tied, [0.0]), 2 * log(2), rtol=1e-10)
    end

    @testset "No Events" begin
        none = CoxRegression(resp=[(t, false) for (t, _) in resp], feat=X)
        store = OptimizationProblems.allocate(none, hess=true)
        OptimizationProblems.objgrad!(none, store=store, x=x0)
        OptimizationProblems.hess!(none, store=store, x=x0)
        @test store[:obj] == 0.0
        @test store[:grad] == zeros(2)
        @test store[:hess] == zeros(2, 2)
    end

    @testset "Gradient and Hessian" begin
        h = 1e-6

        # Gradient against finite differences of the objective
        fd = [(fobj(p, x0 .+ h .* e) - fobj(p, x0 .- h .* e)) / (2h)
            for e in ([1.0, 0.0], [0.0, 1.0])]
        @test isapprox(fgrad(p, x0), fd, rtol=1e-6)

        # Hessian against finite differences of the gradient
        store = OptimizationProblems.allocate(p, hess=true)
        OptimizationProblems.hess!(p, store=store, x=x0)
        fdh = hcat([(fgrad(p, x0 .+ h .* e) - fgrad(p, x0 .- h .* e)) / (2h)
            for e in ([1.0, 0.0], [0.0, 1.0])]...)
        @test isapprox(store[:hess], fdh, rtol=1e-5)
        @test issymmetric(store[:hess])
        @test all(eigvals(Symmetric(store[:hess])) .> 0)

        # reset = false accumulates
        OptimizationProblems.hess!(p, store=store, x=x0, reset=false)
        @test isapprox(store[:hess], 2 .* fdh, rtol=1e-5)
    end

    @testset "Gradient and Hessian with Ties" begin
        h = 1e-6
        pt = CoxRegression(
            resp=[(1.0, true), (1.0, true), (2.0, false), (3.0, true), (3.0, true)],
            feat=[0.5 1.0; 1.5 0.2; 0.3 0.8; 1.1 1.3; 0.7 0.4]
        )
        xt = [0.3, -0.2]

        # Gradient against finite differences of the objective
        fdt = [(fobj(pt, xt .+ h .* e) - fobj(pt, xt .- h .* e)) / (2h)
            for e in ([1.0, 0.0], [0.0, 1.0])]
        @test isapprox(fgrad(pt, xt), fdt, rtol=1e-6)

        # Hessian against finite differences of the gradient
        storet = OptimizationProblems.allocate(pt, hess=true)
        OptimizationProblems.hess!(pt, store=storet, x=xt)
        fdht = hcat([(fgrad(pt, xt .+ h .* e) - fgrad(pt, xt .- h .* e)) / (2h)
            for e in ([1.0, 0.0], [0.0, 1.0])]...)
        @test isapprox(storet[:hess], fdht, rtol=1e-5)

        # Objective and gradient together
        OptimizationProblems.objgrad!(pt, store=storet, x=xt)
        @test isapprox(storet[:obj], fobj(pt, xt), rtol=1e-12)
        @test isapprox(storet[:grad], fgrad(pt, xt), rtol=1e-12)
    end

    @testset "Objective and Gradient Together" begin
        store = OptimizationProblems.allocate(p)
        OptimizationProblems.objgrad!(p, store=store, x=x0)
        @test isapprox(store[:obj], fobj(p, x0), rtol=1e-12)
        @test isapprox(store[:grad], fgrad(p, x0), rtol=1e-12)

        # reset = false accumulates
        OptimizationProblems.objgrad!(p, store=store, x=x0, reset=false)
        @test isapprox(store[:obj], 2 * fobj(p, x0), rtol=1e-12)
        @test isapprox(store[:grad], 2 .* fgrad(p, x0), rtol=1e-12)
    end

    @testset "Input Order Does Not Matter" begin
        perm = [5, 2, 8, 1, 7, 3, 6, 4]
        pp = CoxRegression(resp=resp[perm], feat=X[perm, :])
        @test isapprox(fobj(pp, x0), fobj(p, x0), rtol=1e-12)
        @test isapprox(fgrad(pp, x0), fgrad(p, x0), rtol=1e-12)
    end

    @testset "Batch" begin
        # A full batch is the same as no batch
        full = collect(1:8)
        store = OptimizationProblems.allocate(p, hess=true)
        OptimizationProblems.objgrad!(p, store=store, x=x0, batch=full)
        OptimizationProblems.hess!(p, store=store, x=x0, batch=full)
        @test isapprox(store[:obj], fobj(p, x0), rtol=1e-12)
        @test isapprox(store[:grad], fgrad(p, x0), rtol=1e-12)

        # At x = 0 every weight is 1, so the term of a filled order is log of the
        # number of orders still waiting, and a right-censored order has no term
        function fobj_batch(batch)
            store = OptimizationProblems.allocate(p)
            OptimizationProblems.obj!(p, store=store, x=zeros(2), batch=batch)
            return store[:obj]
        end
        @test isapprox(fobj_batch([1]), log(8), rtol=1e-12)
        @test isapprox(fobj_batch([6]), log(3), rtol=1e-12)
        @test fobj_batch([4]) == 0.0
        @test isapprox(fobj_batch([1, 6]), log(8) + log(3), rtol=1e-12)

        # Pieces of a partition add up to the full objective, gradient and Hessian
        pieces = [[1, 2, 3], [4, 5], [6, 7, 8]]
        total = OptimizationProblems.allocate(p, hess=true)
        for b in pieces
            OptimizationProblems.obj!(p, store=total, x=x0, batch=b, reset=false)
            OptimizationProblems.grad!(p, store=total, x=x0, batch=b, reset=false)
            OptimizationProblems.hess!(p, store=total, x=x0, batch=b, reset=false)
        end
        whole = OptimizationProblems.allocate(p, hess=true)
        OptimizationProblems.objgrad!(p, store=whole, x=x0)
        OptimizationProblems.hess!(p, store=whole, x=x0)
        @test isapprox(total[:obj], whole[:obj], rtol=1e-10)
        @test isapprox(total[:grad], whole[:grad], rtol=1e-10)
        @test isapprox(total[:hess], whole[:hess], rtol=1e-10)

        # Counters record the fraction of the observations used
        pb = CoxRegression(resp=resp, feat=X)
        OptimizationProblems.obj!(pb, store=OptimizationProblems.allocate(pb), x=x0,
            batch=1:4)
        @test pb.counters[:obj].batch_equivalent == 0.5
    end

    @testset "Counters" begin
        pc = CoxRegression(resp=resp, feat=X)
        store = OptimizationProblems.allocate(pc, hess=true)
        OptimizationProblems.obj!(pc, store=store, x=x0)
        @test pc.counters[:obj].batch_equivalent == 1.0
        @test pc.counters[:obj].block_equivalent == 1.0
        OptimizationProblems.grad!(pc, store=store, x=x0)
        OptimizationProblems.hess!(pc, store=store, x=x0)
        @test pc.counters[:grad].batch_equivalent == 1.0
        @test pc.counters[:hess].batch_equivalent == 1.0
        OptimizationProblems.objgrad!(pc, store=store, x=x0)
        @test pc.counters[:obj].batch_equivalent == 2.0
        @test pc.counters[:grad].batch_equivalent == 2.0
    end

end

end