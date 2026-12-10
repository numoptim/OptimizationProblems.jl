module TestCoxConstructors

using Test, OptimizationProblems

@testset "Cox Regression: Constructors" begin

    @testset "Random Constructor" begin
        for T in [Float16, Float32, Float64]
            p = CoxRegression(T, num_param=3, num_obs=20)

            @test p isa OptimizationProblems.CoxModel{T}
            @test p.num_param == 3
            @test p.num_obs == 20
            @test typeof(p.resp) == Vector{Tuple{T, Bool}}
            @test typeof(p.feat) == Matrix{T}
            @test size(p.feat) == (20, 3)
            @test length(p.resp) == 20
            @test all(isfinite, first.(p.resp))
            @test all(first.(p.resp) .>= 0)
            @test issorted(first.(p.resp))
            @test p.name == "Cox Regression"
        end

        # Number of parameters should be at least one
        @test_throws ArgumentError CoxRegression(Float64, num_param=0, num_obs=10)

        # Number of observations should be at least one
        @test_throws ArgumentError CoxRegression(Float64, num_param=2, num_obs=0)
    end

    @testset "User-Supplied Data" begin
        resp = [(20.0, false), (8.0, true), (12.0, true)]
        X = [15.0 6.0; 5.0 2.0; 10.0 5.0]

        p = CoxRegression(resp=resp, feat=X)

        # Data is sorted by time, and rows stay paired
        @test p.resp == [(8.0, true), (12.0, true), (20.0, false)]
        @test p.feat == [5.0 2.0; 10.0 5.0; 15.0 6.0]

        # Counters exist
        for key in [:obj, :grad, :hess, :residual, :jacobian]
            @test haskey(p.counters, key)
        end

        # Number of observations must match between resp and feat
        @test_throws DimensionMismatch CoxRegression(
            resp=[(1.0, true), (2.0, false)], feat=X
        )

        # Times must be non-negative
        @test_throws DomainError CoxRegression(
            resp=[(-1.0, true), (2.0, false), (3.0, true)], feat=X
        )

        # Number of parameters should be at least one
        @test_throws ArgumentError CoxRegression(
            resp=fill((1.0, true), 10), feat=zeros(10, 0)
        )

        # Number of observations should be at least one
        @test_throws ArgumentError CoxRegression(
            resp=Tuple{Float64, Bool}[], feat=zeros(0, 3)
        )

        # Times and features must share one type
        @test_throws MethodError CoxRegression(
            resp=[(1.0, true), (2.0, false)], feat=Float32[1 2; 3 4]
        )
    end

    @testset "Cox-Specific Checks" begin
        resp = [(20.0, false), (8.0, true), (12.0, true), (5.0, false)]
        X = [15.0 6.0; 5.0 2.0; 10.0 5.0; 7.0 3.0]
        resp0, X0 = copy(resp), copy(X)

        p = CoxRegression(resp=resp, feat=X, name="my cox")

        # Name keyword
        @test p.name == "my cox"

        # Inputs are not modified by the sorting
        @test resp == resp0
        @test X == X0

        # Types
        @test typeof(p.resp) == Vector{Tuple{Float64, Bool}}
        @test typeof(p.feat) == Matrix{Float64}

        # Rows stay paired with their responses after sorting
        order = sortperm(resp, by=first)
        @test p.resp == resp[order]
        @test p.feat == X[order, :]

        # No intercept column is added
        @test size(p.feat) == (4, 2)

        # Shuffled input gives the same problem
        shuffle = [3, 1, 4, 2]
        p2 = CoxRegression(resp=resp[shuffle], feat=X[shuffle, :])
        @test p2.resp == p.resp
        @test p2.feat == p.feat

        # Counters start at zero with the right totals
        for key in [:obj, :grad, :hess, :residual, :jacobian]
            @test p.counters[key].batch_total == 4
            @test p.counters[key].block_total == 2
        end

        # Ties are allowed
        tied = CoxRegression(
            resp=[(5.0, true), (5.0, false), (9.0, true)],
            feat=[1.0 2.0; 3.0 4.0; 5.0 6.0]
        )
        @test tied.num_obs == 3

        # A time of zero and no events at all are allowed
        q = CoxRegression(
            resp=[(0.0, false), (1.0, false)], feat=[1.0 2.0; 3.0 4.0]
        )
        @test q.num_obs == 2
    end

end

end