"""
    CoxModel{T} <: OptimizationProblem

Data for the negative partial log-likelihood of a Cox proportional hazards model.
    Observations are sorted by time so that the observations still at risk at a given
    time are the rows from that point on.

# Fields
- `name::String`, the name of the problem
- `counters::Dict{Symbol, Counter}`, counters for objective information
- `num_param::Int64`, dimension of the optimization parameter
- `num_obs::Int64`, the total number of observations
- `resp::Vector{Tuple{T, Bool}}`, one pair `(t, δ)` per observation, where `t` is the
    event or censoring time and `δ` is `true` if the event was observed and `false`
    if the observation is right-censored. Sorted increasingly by `t`.
- `feat::Matrix{T}`, the features, one row per observation, in the order of `resp`
"""
struct CoxModel{T<:Real} <: OptimizationProblem
    name::String
    counters::Dict{Symbol,Counter}
    num_param::Int64
    num_obs::Int64
    resp::Vector{Tuple{T,Bool}}
    feat::Matrix{T}
end

"""
    CoxRegression(; resp::Vector{Tuple{T, Bool}}, feat::Matrix{T},
        name::String="Cox Regression") where T<:Real

Constructs a Cox proportional hazards problem from user-supplied responses, `resp`,
    and a feature matrix, `feat`. Each entry of `resp` is a pair `(t, δ)`, where `t`
    is the event or censoring time, and `δ` is `true` if the event was observed and
    `false` if the observation is right-censored. The data are sorted by `t`.
    Returns a `CoxModel{T}`.
"""
function CoxRegression(;
    resp::Vector{Tuple{T,Bool}}, feat::Matrix{T}, name::String="Cox Regression"
) where {T<:Real}
    num_obs, num_param = size(feat)

    num_param < 1 && throw(ArgumentError("`num_param` must be at least one."))
    num_obs < 1 && throw(ArgumentError("`num_obs` must be at least one."))
    num_obs != length(resp) && throw(DimensionMismatch("length of `resp` must \
        equal the number of rows in `feat`."))
    any(pair -> pair[1] < 0, resp) &&
        throw(DomainError("times in `resp` must be non-negative valued."))

    # Sort by time, so the observations still at risk at resp[i] are rows i, ..., num_obs
    order = sortperm(resp; by=first)

    return CoxModel(
        name,
        Dict{Symbol,Counter}(
            :obj => Counter(; block_total=num_param, batch_total=num_obs),
            :grad => Counter(; block_total=num_param, batch_total=num_obs),
            :hess => Counter(; block_total=num_param, batch_total=num_obs),
            :residual => Counter(; block_total=num_param, batch_total=num_obs),
            :jacobian => Counter(; block_total=num_param, batch_total=num_obs),
        ),
        num_param,
        num_obs,
        resp[order],
        feat[order, :],
    )
end

"""
    CoxRegression(::Type{T}; num_param::Int64, num_obs::Int64,
        name::String="Cox Regression") where T<:Real

Constructs a Cox proportional hazards problem where the number of parameters is
    `num_param` and the number of observations is `num_obs`.
    The feature matrix has type `T` and entries that are independent and uniform
    on `(0,1)`. It has no column of ones, because a constant effect is absorbed by
    the baseline hazard. Event times come from a model with constant baseline hazard
    equal to one. They are right-censored by independent Exponential(1) times, so
    `δ` is `true` when the event came first and `false` otherwise.
    Returns a `CoxModel{T}`.
"""
function CoxRegression(
    ::Type{T}; num_param::Int64, num_obs::Int64, name::String="Cox Regression"
) where {T<:Real}
    num_param < 1 && throw(ArgumentError("`num_param` must be at least one."))
    num_obs < 1 && throw(ArgumentError("`num_obs` must be at least one."))

    feat = rand(T, num_obs, num_param)

    # Linear Effect
    η = feat * (randn(T, num_param) ./ num_param)

    # Event times with hazard exp(η), and independent censoring times
    event = [rand(Distributions.Exponential(exp(-ηi))) for ηi in η]
    cens = rand(Distributions.Exponential(one(T)), num_obs)

    # Pairs (t, δ): observed time, and whether the event came first
    resp = [(T(min(event[i], cens[i])), event[i] <= cens[i]) for i in 1:num_obs]

    return CoxRegression(; resp=resp, feat=feat, name=name)
end

"""
    obj!(problem::CoxModel; store::Dict{Symbol, Any}, x::Vector{T},
        reset::Bool=true, batch::AbstractVector{Int64}=Base.OneTo(problem.num_obs)
    ) where T

Updates the value of the negative partial log-likelihood stored in `store[:obj]` for
    the problem specified in `problem`. Only the terms of the observations in `batch`
    are summed, but the observations still at risk at each time are always counted
    using all observations. The indices in `batch` refer to the rows of `problem.resp`,
    which are sorted by time. If `reset` is `true`, then the value of the objective is
    first set to zero. Returns `nothing`.

When several observations share the same time (ties), the Breslow convention is used:
    every event at that time is compared to the same group, namely all observations
    whose time is at least that time. Event times are not broken in any order. See the
    Survival Analysis page of the manual for details.
"""
function obj!(
    problem::CoxModel;
    store::Dict{Symbol,Any},
    x::Vector{T},
    reset::Bool=true,
    batch::AbstractVector{Int64}=Base.OneTo(problem.num_obs),
) where {T}

    # Increment Objective Counter
    increment_batch!(problem.counters[:obj]; size=length(batch))
    increment_block!(problem.counters[:obj]; size=problem.num_param)

    # Linear effects and weights
    η = problem.feat * x
    w = exp.(η)

    # S[i] = sum of w[j] over the observations still at risk at time resp[i][1]
    S = reverse(cumsum(reverse(w)))
    for i in 2:problem.num_obs
        problem.resp[i][1] == problem.resp[i - 1][1] && (S[i] = S[i - 1])
    end

    # Compute Objective
    reset && (store[:obj] = T(0.0))
    for i in batch
        problem.resp[i][2] && (store[:obj] += log(S[i]) - η[i])
    end

    return nothing
end

"""
    grad!(problem::CoxModel; store::Dict{Symbol, Any}, x::Vector{T},
        reset::Bool=true, batch::AbstractVector{Int64}=Base.OneTo(problem.num_obs)
    ) where T

Updates the gradient of the negative partial log-likelihood stored in `store[:grad]`
    for the problem specified in `problem`. Only the terms of the observations in
    `batch` are summed, but the observations still at risk at each time are always
    counted using all observations. The indices in `batch` refer to the rows of
    `problem.resp`, which are sorted by time. Ties are handled as described in
    [`obj!`](@ref). If `reset` is `true`, then the gradient is first set to zero.
    Returns `nothing`.
"""
function grad!(
    problem::CoxModel;
    store::Dict{Symbol,Any},
    x::Vector{T},
    reset::Bool=true,
    batch::AbstractVector{Int64}=Base.OneTo(problem.num_obs),
) where {T}

    # Increment Gradient Counter
    increment_batch!(problem.counters[:grad]; size=length(batch))
    increment_block!(problem.counters[:grad]; size=problem.num_param)

    # Linear effects and weights
    η = problem.feat * x
    w = exp.(η)

    # S[i] = sum of w[j] over the observations still at risk at time resp[i][1]
    S = reverse(cumsum(reverse(w)))

    # WX[i, :] = sum of w[j] * feat[j, :] over the same observations
    WX = reverse(cumsum(reverse(w .* problem.feat; dims=1); dims=1); dims=1)

    # Tied times share one risk set (Breslow)
    for i in 2:problem.num_obs
        if problem.resp[i][1] == problem.resp[i - 1][1]
            S[i] = S[i - 1]
            WX[i, :] = WX[i - 1, :]
        end
    end

    # Compute Gradient
    reset && (store[:grad] = zeros(T, problem.num_param))
    for i in batch
        problem.resp[i][2] && (store[:grad] .+= WX[i, :] ./ S[i] .- problem.feat[i, :])
    end

    return nothing
end

"""
    hess!(problem::CoxModel; store::Dict{Symbol, Any}, x::Vector{T},
        reset::Bool=true, batch::AbstractVector{Int64}=Base.OneTo(problem.num_obs)
    ) where T

Updates the Hessian of the negative partial log-likelihood stored in `store[:hess]`
    for the problem specified in `problem`. Only the terms of the observations in
    `batch` are summed, but the observations still at risk at each time are always
    counted using all observations. The indices in `batch` refer to the rows of
    `problem.resp`, which are sorted by time. Ties are handled as described in
    [`obj!`](@ref). If `reset` is `true`, then the Hessian is first set to zero.
    Returns `nothing`.
"""
function hess!(
    problem::CoxModel;
    store::Dict{Symbol,Any},
    x::Vector{T},
    reset::Bool=true,
    batch::AbstractVector{Int64}=Base.OneTo(problem.num_obs),
) where {T}

    # Increment Hessian Counter
    increment_batch!(problem.counters[:hess]; size=length(batch))
    increment_block!(problem.counters[:hess]; size=problem.num_param)

    # Linear effects and weights
    η = problem.feat * x
    w = exp.(η)

    # S[i] and WX[i, :] as in grad!
    S = reverse(cumsum(reverse(w)))
    WX = reverse(cumsum(reverse(w .* problem.feat; dims=1); dims=1); dims=1)

    # WXX[i, :, :] = sum of w[j] * feat[j, :] * feat[j, :]' over the observations at risk
    WXX = zeros(T, problem.num_obs, problem.num_param, problem.num_param)
    running = zeros(T, problem.num_param, problem.num_param)
    for i in problem.num_obs:-1:1
        running .+= w[i] .* (problem.feat[i, :] * problem.feat[i, :]')
        WXX[i, :, :] = running
    end

    # Tied times share one risk set (Breslow)
    for i in 2:problem.num_obs
        if problem.resp[i][1] == problem.resp[i - 1][1]
            S[i] = S[i - 1]
            WX[i, :] = WX[i - 1, :]
            WXX[i, :, :] = WXX[i - 1, :, :]
        end
    end

    # Compute Hessian
    reset && (store[:hess] = zeros(T, problem.num_param, problem.num_param))
    for i in batch
        if problem.resp[i][2]
            store[:hess] .+= WXX[i, :, :] ./ S[i] .- (WX[i, :] * WX[i, :]') ./ S[i]^2
        end
    end

    return nothing
end

"""
    objgrad!(problem::CoxModel; store::Dict{Symbol, Any}, x::Vector{T},
        reset::Bool=true, batch::AbstractVector{Int64}=Base.OneTo(problem.num_obs)
    ) where T

Updates the objective in `store[:obj]` and the gradient in `store[:grad]` of the
    negative partial log-likelihood for the problem specified in `problem`, sharing
    the computation between the two. Only the terms of the observations in `batch`
    are summed, but the observations still at risk at each time are always counted
    using all observations. The indices in `batch` refer to the rows of
    `problem.resp`, which are sorted by time. If `reset` is `true`, then both are
    first set to zero. Returns `nothing`.
"""
function objgrad!(
    problem::CoxModel;
    store::Dict{Symbol,Any},
    x::Vector{T},
    reset::Bool=true,
    batch::AbstractVector{Int64}=Base.OneTo(problem.num_obs),
) where {T}

    # Increment Objective and Gradient Counters
    increment_batch!(problem.counters[:obj]; size=length(batch))
    increment_block!(problem.counters[:obj]; size=problem.num_param)
    increment_batch!(problem.counters[:grad]; size=length(batch))
    increment_block!(problem.counters[:grad]; size=problem.num_param)

    # Linear effects and weights
    η = problem.feat * x
    w = exp.(η)

    # S[i] and WX[i, :] as in grad!
    S = reverse(cumsum(reverse(w)))
    WX = reverse(cumsum(reverse(w .* problem.feat; dims=1); dims=1); dims=1)

    # Tied times share one risk set (Breslow)
    for i in 2:problem.num_obs
        if problem.resp[i][1] == problem.resp[i - 1][1]
            S[i] = S[i - 1]
            WX[i, :] = WX[i - 1, :]
        end
    end

    # Compute Objective and Gradient
    if reset
        store[:obj] = T(0.0)
        store[:grad] = zeros(T, problem.num_param)
    end
    for i in batch
        if problem.resp[i][2]
            store[:obj] += log(S[i]) - η[i]
            store[:grad] .+= WX[i, :] ./ S[i] .- problem.feat[i, :]
        end
    end

    return nothing
end

"""
    allocate(problem::CoxModel; type::DataType=Float64, obj::Bool=true,
        grad::Bool=true, hess::Bool=false, weights::Bool=false,
        residual::Bool=false, jacobian::Bool=false)

Allocates storage in a `Dict` for calculating objective information. Each option set
    to `true` adds its key: `:obj` with value `type(0.0)`, `:grad` with
    `zeros(type, problem.num_param)`, `:hess` with
    `zeros(type, problem.num_param, problem.num_param)`, `:weights` and `:residual`
    with `zeros(type, problem.num_obs)`, and `:jacobian` with
    `zeros(type, problem.num_obs, problem.num_param)`. Returns a
    `Dict{Symbol, Any}`.
"""
function allocate(
    problem::CoxModel;
    type::DataType=Float64,
    obj::Bool=true,
    grad::Bool=true,
    hess::Bool=false,
    weights::Bool=false,
    residual::Bool=false,
    jacobian::Bool=false,
)

    # Initialize Empty Store
    store = Dict{Symbol,Any}()

    # For each object to be stored, add to store
    obj && push!(store, :obj => type(0.0))
    grad && push!(store, :grad => zeros(type, problem.num_param))
    hess && push!(store, :hess => zeros(type, problem.num_param, problem.num_param))
    weights && push!(store, :weights => zeros(type, problem.num_obs))
    residual && push!(store, :residual => zeros(type, problem.num_obs))
    jacobian && push!(store, :jacobian => zeros(type, problem.num_obs, problem.num_param))

    return store
end
