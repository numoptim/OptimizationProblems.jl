"""
    CoxModel{T} <: OptimizationProblem

Data for the negative partial log-likelihood of a Cox proportional hazards model.
    Observations are sorted by `time` so that risk sets are suffixes of the data.

# Fields
- `name::String`, the name of the problem
- `counters::Dict{Symbol, Counter}`, counters for objective information
- `num_param::Int64`, dimension of the optimization parameter
- `num_obs::Int64`, the total number of observations
- `time::Vector{T}`, event or censoring times, sorted increasingly
- `status::Vector{Int64}`, `1` if the event was observed and `0` if right-censored
- `feat::Matrix{T}`, the features, one row per observation, in the order of `time`
"""
struct CoxModel{T<:Real} <: OptimizationProblem
    name::String
    counters::Dict{Symbol, Counter}
    num_param::Int64
    num_obs::Int64
    time::Vector{T}
    status::Vector{Int64}
    feat::Matrix{T}
end

"""
    CoxRegression(; time::Vector{T}, status::Vector{Int64}, feat::Matrix{T},
        name::String="Cox Regression") where T<:Real

Constructs a Cox proportional hazards problem from user-supplied event or censoring
    times, `time`, event indicators, `status`, and a feature matrix, `feat`.
    Entry `status[i]` is `1` if the event was observed and `0` if the observation is
    right-censored. The data are sorted by `time`.
    Returns a `CoxModel{T}`.
"""
function CoxRegression(;
    time::Vector{T},
    status::Vector{Int64},
    feat::Matrix{T},
    name::String="Cox Regression"
) where T<:Real

    num_obs, num_param = size(feat)

    num_param < 1 && throw(ArgumentError("`num_param` must be at least one."))
    num_obs < 1 && throw(ArgumentError("`num_obs` must be at least one."))
    num_obs != length(time) && throw(DimensionMismatch("length of `time` must \
        equal the number of rows in `feat`."))
    num_obs != length(status) && throw(DimensionMismatch("length of `status` must \
        equal the number of rows in `feat`."))
    any(time .< 0) && throw(DomainError("`time` must be non-negative valued."))
    any(s -> s != 0 && s != 1, status) &&
        throw(DomainError("`status` must be either 0 or 1."))

    # Sort by time, so the orders still waiting at time[i] are rows i, ..., num_obs
    order = sortperm(time)

    return CoxModel(
        name,
        Dict{Symbol, Counter}(
            :obj => Counter(block_total=num_param, batch_total=num_obs),
            :grad => Counter(block_total=num_param, batch_total=num_obs),
            :hess => Counter(block_total=num_param, batch_total=num_obs),
            :residual => Counter(block_total=num_param, batch_total=num_obs),
            :jacobian => Counter(block_total=num_param, batch_total=num_obs)
        ),
        num_param,
        num_obs,
        time[order],
        status[order],
        feat[order, :]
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
    `status` is `1` when the event came first and `0` otherwise.
    Returns a `CoxModel{T}`.
"""
function CoxRegression(
    ::Type{T};
    num_param::Int64,
    num_obs::Int64,
    name::String="Cox Regression"
) where T<:Real

    num_param < 1 && throw(ArgumentError("`num_param` must be at least one."))
    num_obs < 1 && throw(ArgumentError("`num_obs` must be at least one."))

    feat = rand(T, num_obs, num_param)

    # Linear Effect
    η = feat * (randn(T, num_param) ./ num_param)

    # Event times with hazard exp(η), and independent censoring times
    event = [rand(Distributions.Exponential(exp(-ηi))) for ηi in η]
    cens = rand(Distributions.Exponential(one(T)), num_obs)

    return CoxRegression(
        time=T.(min.(event, cens)),
        status=Int64.(event .<= cens),
        feat=feat,
        name=name
    )
end

"""
    obj!(problem::CoxModel; store::Dict{Symbol, Any}, x::Vector{T},
        reset::Bool=true) where T

Updates the value of the negative partial log-likelihood stored in `store[:obj]` for
    the problem specified in `problem`, using all observations. Ties are handled with
    the Breslow convention. If `reset` is `true`, then the value of the objective is
    first set to zero. Returns `nothing`.
"""
function obj!(
    problem::CoxModel;
    store::Dict{Symbol, Any},
    x::Vector{T},
    reset::Bool=true
) where T

    # Increment Objective Counter
    increment_batch!(problem.counters[:obj], size=problem.num_obs)
    increment_block!(problem.counters[:obj], size=problem.num_param)

    # Linear effects and weights
    η = problem.feat * x
    w = exp.(η)

    # S[i] = sum of w[j] over the orders still waiting at time[i]
    S = reverse(cumsum(reverse(w)))
    for i in 2:problem.num_obs
        problem.time[i] == problem.time[i-1] && (S[i] = S[i-1])
    end

    # Compute Objective
    reset && (store[:obj] = T(0.0))
    for i in 1:problem.num_obs
        problem.status[i] == 1 && (store[:obj] += log(S[i]) - η[i])
    end

    return nothing
end

"""
    grad!(problem::CoxModel; store::Dict{Symbol, Any}, x::Vector{T},
        reset::Bool=true) where T

Updates the gradient of the negative partial log-likelihood stored in `store[:grad]`
    for the problem specified in `problem`, using all observations. Ties are handled
    with the Breslow convention. If `reset` is `true`, then the gradient is first set
    to zero. Returns `nothing`.
"""
function grad!(
    problem::CoxModel;
    store::Dict{Symbol, Any},
    x::Vector{T},
    reset::Bool=true
) where T

    # Increment Gradient Counter
    increment_batch!(problem.counters[:grad], size=problem.num_obs)
    increment_block!(problem.counters[:grad], size=problem.num_param)

    # Linear effects and weights
    η = problem.feat * x
    w = exp.(η)

    # S[i] = sum of w[j] over the orders still waiting at time[i]
    S = reverse(cumsum(reverse(w)))

    # WX[i, :] = sum of w[j] * feat[j, :] over the same orders
    WX = reverse(cumsum(reverse(w .* problem.feat, dims=1), dims=1), dims=1)

    # Tied times share one risk set (Breslow)
    for i in 2:problem.num_obs
        if problem.time[i] == problem.time[i-1]
            S[i] = S[i-1]
            WX[i, :] = WX[i-1, :]
        end
    end

    # Compute Gradient
    reset && (store[:grad] = zeros(T, problem.num_param))
    for i in 1:problem.num_obs
        problem.status[i] == 1 &&
            (store[:grad] .+= WX[i, :] ./ S[i] .- problem.feat[i, :])
    end

    return nothing
end

"""
    hess!(problem::CoxModel; store::Dict{Symbol, Any}, x::Vector{T},
        reset::Bool=true) where T

Updates the Hessian of the negative partial log-likelihood stored in `store[:hess]`
    for the problem specified in `problem`, using all observations. Ties are handled
    with the Breslow convention. If `reset` is `true`, then the Hessian is first set
    to zero. Returns `nothing`.
"""
function hess!(
    problem::CoxModel;
    store::Dict{Symbol, Any},
    x::Vector{T},
    reset::Bool=true
) where T

    # Increment Hessian Counter
    increment_batch!(problem.counters[:hess], size=problem.num_obs)
    increment_block!(problem.counters[:hess], size=problem.num_param)

    # Linear effects and weights
    η = problem.feat * x
    w = exp.(η)

    # S[i] and WX[i, :] as in grad!
    S = reverse(cumsum(reverse(w)))
    WX = reverse(cumsum(reverse(w .* problem.feat, dims=1), dims=1), dims=1)

    # WXX[i, :, :] = sum of w[j] * feat[j, :] * feat[j, :]' over the orders still waiting
    WXX = zeros(T, problem.num_obs, problem.num_param, problem.num_param)
    running = zeros(T, problem.num_param, problem.num_param)
    for i in problem.num_obs:-1:1
        running .+= w[i] .* (problem.feat[i, :] * problem.feat[i, :]')
        WXX[i, :, :] = running
    end

    # Tied times share one risk set (Breslow)
    for i in 2:problem.num_obs
        if problem.time[i] == problem.time[i-1]
            S[i] = S[i-1]
            WX[i, :] = WX[i-1, :]
            WXX[i, :, :] = WXX[i-1, :, :]
        end
    end

    # Compute Hessian
    reset && (store[:hess] = zeros(T, problem.num_param, problem.num_param))
    for i in 1:problem.num_obs
        if problem.status[i] == 1
            store[:hess] .+= WXX[i, :, :] ./ S[i] .- (WX[i, :] * WX[i, :]') ./ S[i]^2
        end
    end

    return nothing
end

"""
    objgrad!(problem::CoxModel; store::Dict{Symbol, Any}, x::Vector{T},
        reset::Bool=true) where T

Updates the objective in `store[:obj]` and the gradient in `store[:grad]` of the
    negative partial log-likelihood for the problem specified in `problem`, using
    all observations and sharing the computation between the two. If `reset` is
    `true`, then both are first set to zero. Returns `nothing`.
"""
function objgrad!(
    problem::CoxModel;
    store::Dict{Symbol, Any},
    x::Vector{T},
    reset::Bool=true
) where T

    # Increment Objective and Gradient Counters
    increment_batch!(problem.counters[:obj], size=problem.num_obs)
    increment_block!(problem.counters[:obj], size=problem.num_param)
    increment_batch!(problem.counters[:grad], size=problem.num_obs)
    increment_block!(problem.counters[:grad], size=problem.num_param)

    # Linear effects and weights
    η = problem.feat * x
    w = exp.(η)

    # S[i] and WX[i, :] as in grad!
    S = reverse(cumsum(reverse(w)))
    WX = reverse(cumsum(reverse(w .* problem.feat, dims=1), dims=1), dims=1)

    # Tied times share one risk set (Breslow)
    for i in 2:problem.num_obs
        if problem.time[i] == problem.time[i-1]
            S[i] = S[i-1]
            WX[i, :] = WX[i-1, :]
        end
    end

    # Compute Objective and Gradient
    if reset
        store[:obj] = T(0.0)
        store[:grad] = zeros(T, problem.num_param)
    end
    for i in 1:problem.num_obs
        if problem.status[i] == 1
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
    obj && push!(store, :obj=> type(0.0))
    grad && push!(store, :grad=> zeros(type, problem.num_param))
    hess && push!(store, :hess=> zeros(type, problem.num_param, problem.num_param))
    weights && push!(store, :weights=> zeros(type, problem.num_obs))
    residual && push!(store, :residual=> zeros(type, problem.num_obs))
    jacobian && push!(store, :jacobian=> zeros(type, problem.num_obs, problem.num_param))

    return store
end