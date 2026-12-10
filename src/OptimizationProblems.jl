module OptimizationProblems

using OptimizationModels, LinearAlgebra, Random, Distributions

include("glm/generalized_linear_models.jl")
include("survival/cox.jl")

# Optimization interface
export allocate, grad!, hess!, obj!, objgrad!

# Generalized linear models
export BinomialRegression, ExponentialRegression, GeometricRegression,
    InverseGaussianRegression, LinearRegression, LogisticRegression,
    NegativeBinomialRegression, PoissonRegression

# Survival analysis
export CoxRegression

end # module OptimizationProblems