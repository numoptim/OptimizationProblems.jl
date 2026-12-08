module TestCoxConstructors

using Test, OptimizationProblems

@testset "Cox Regression: Constructors" begin

    @testset "Random Constructor" begin
        for T in [Float16, Float32, Float64]
            p = CoxRegression(T, num_param=3, num_obs=20)

            @test p isa OptimizationProblems.CoxModel{T}
            @test p.num_param == 3
            @test p.num_obs == 20
            @test typeof(p.time) == Vector{T}
            @test typeof(p.status) == Vector{Int64}
            @test typeof(p.feat) == Matrix{T}
            @test size(p.feat) == (20, 3)
            @test length(p.time) == 20
            @test length(p.status) == 20
            @test all(isfinite, p.time)
            @test all(p.time .>= 0)
            @test all(s -> s == 0 || s == 1, p.status)
            @test issorted(p.time)
            @test p.name == "Cox Regression"
        end

        # Number of parameters should be at least one
        @test_throws ArgumentError CoxRegression(Float64, num_param=0, num_obs=10)

        # Number of observations should be at least one
        @test_throws ArgumentError CoxRegression(Float64, num_param=2, num_obs=0)
    end

    @testset "User-Supplied Data" begin
        t = [20.0, 8.0, 12.0]
        δ = [0, 1, 1]
        X = [15.0 6.0; 5.0 2.0; 10.0 5.0]

        p = CoxRegression(time=t, status=δ, feat=X)

        # Data is sorted by time, and rows stay paired
        @test p.time == [8.0, 12.0, 20.0]
        @test p.status == [1, 1, 0]
        @test p.feat == [5.0 2.0; 10.0 5.0; 15.0 6.0]

        # Counters exist
        for key in [:obj, :grad, :hess, :residual, :jacobian]
            @test haskey(p.counters, key)
        end

        # Number of observations must match across time, status, and feat
        @test_throws DimensionMismatch CoxRegression(
            time=[1.0, 2.0], status=[1, 0, 1], feat=X
        )
        @test_throws DimensionMismatch CoxRegression(
            time=t, status=[1, 0], feat=X
        )

        # Times must be non-negative
        @test_throws DomainError CoxRegression(
            time=[-1.0, 2.0, 3.0], status=δ, feat=X
        )

        # Status must be 0 or 1
        @test_throws DomainError CoxRegression(
            time=t, status=[1, 2, 0], feat=X
        )

        # Number of parameters should be at least one
        @test_throws ArgumentError CoxRegression(
            time=ones(10), status=ones(Int64, 10), feat=zeros(10, 0)
        )

        # Number of observations should be at least one
        @test_throws ArgumentError CoxRegression(
            time=Float64[], status=Int64[], feat=zeros(0, 3)
        )
    end

    @testset "Cox-Specific Checks" begin
        t = [20.0, 8.0, 12.0, 5.0]
        δ = [0, 1, 1, 0]
        X = [15.0 6.0; 5.0 2.0; 10.0 5.0; 7.0 3.0]
        t0, δ0, X0 = copy(t), copy(δ), copy(X)

        p = CoxRegression(time=t, status=δ, feat=X, name="my cox")

        # Name keyword
        @test p.name == "my cox"

        # Inputs are not modified by the sorting
        @test t == t0
        @test δ == δ0
        @test X == X0

        # Types
        @test typeof(p.time) == Vector{Float64}
        @test typeof(p.status) == Vector{Int64}
        @test typeof(p.feat) == Matrix{Float64}

        # Rows stay paired with their times after sorting
        order = sortperm(t)
        @test p.time == t[order]
        @test p.status == δ[order]
        @test p.feat == X[order, :]

        # No intercept column is added
        @test size(p.feat) == (4, 2)

        # Shuffled input gives the same problem
        shuffle = [3, 1, 4, 2]
        p2 = CoxRegression(time=t[shuffle], status=δ[shuffle], feat=X[shuffle, :])
        @test p2.time == p.time
        @test p2.status == p.status
        @test p2.feat == p.feat

        # Counters start at zero with the right totals
        for key in [:obj, :grad, :hess, :residual, :jacobian]
            @test p.counters[key].batch_total == 4
            @test p.counters[key].block_total == 2
        end

        # Ties are allowed
        tied = CoxRegression(
            time=[5.0, 5.0, 9.0], status=[1, 0, 1], feat=[1.0 2.0; 3.0 4.0; 5.0 6.0]
        )
        @test tied.num_obs == 3

        # A time of zero and no fills at all are allowed
        q = CoxRegression(time=[0.0, 1.0], status=[0, 0], feat=[1.0 2.0; 3.0 4.0])
        @test q.num_obs == 2
    end

end

end