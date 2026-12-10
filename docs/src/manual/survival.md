# Survival Analysis

Survival analysis models how long it takes for an event to happen: a patient to
recover, a loan to default, or a limit order to be filled. This page uses limit orders
as a running example.

A limit order to buy a stock says "buy at this price or better". It sits in a queue
until it is filled, or until the trader cancels it. We want to know which features of
an order make it fill faster or slower. In the data below, each order has two features:

- ``x_1``: the distance of the order's price from the best price, in cents,
- ``x_2``: the number of shares ahead of it in the queue, in hundreds.

| Order | ``x_1`` (distance) | ``x_2`` (queue) | Time (s) | Filled? |
|:-----:|:------------------:|:---------------:|:--------:|:-------:|
| A     | 5                  | 2               | 8        | yes     |
| B     | 10                 | 5               | 12       | yes     |
| C     | 15                 | 4               | 18       | yes     |
| D     | 15                 | 6               | 20       | no      |
| E     | 20                 | 7               | 24       | no      |
| F     | 20                 | 9               | 30       | yes     |
| G     | 25                 | 10              | 36       | no      |
| H     | 25                 | 12              | 45       | yes     |

## Right-censored observations

Orders D, E and G were cancelled before they filled. We do not know how long they
would have waited, only that it was *at least* as long as the time we watched them.
Such an observation is called *right-censored*. It is not a failure of the data. It is
partial information, and the model uses it: an order that waited 36 seconds without
filling tells us something about how slow orders behave.

So each observation is a pair ``(t_i, \delta_i)``:

- ``t_i \geq 0`` is the time we watched the order, in seconds,
- ``\delta_i`` is `true` if the order filled at time ``t_i``, and `false` if it was
  right-censored at ``t_i``.

Together with the features ``x_i`` of each order, these pairs are everything the
package needs. They are passed in the `resp` argument.

## Cox Proportional Hazards Regression

### The hazard

The *hazard* of an order is how fast it is filling right now, given that it has not
filled yet. Think of it as the number of fills per waiting order per second. A high
hazard means orders fill quickly. A low hazard means they wait.

### The model

The Cox model says the hazard of order ``i`` is

```math
h_i(t) = h_0(t)\, e^{\eta_i}, \qquad
\eta_i = \beta^T x_i = \beta_1 x_{i1} + \beta_2 x_{i2}.
```

Here ``h_0(t)`` is the *baseline hazard*: the hazard of a reference order with
``\eta = 0``, which is the same for everyone. The factor ``e^{\eta_i}`` speeds an
order up or slows it down depending on its features.

The coefficients ``\beta`` say how much each feature matters:

- If ``\beta_k`` is **negative**, larger values of feature ``k`` make orders fill
  **more slowly**. Orders farther from the best price, or farther back in the queue,
  should wait longer, so we expect ``\beta_1 < 0`` and ``\beta_2 < 0``.
- If ``\beta_k`` is **positive**, larger values make orders fill faster.
- Increasing feature ``k`` by one multiplies the hazard by ``e^{\beta_k}``.

In the example below we use ``\beta = (-0.05, -0.10)``. These values are not fitted.
They are just a guess to show the calculation. Order A has
``\eta_A = -0.05 \cdot 5 - 0.10 \cdot 2 = -0.45``, so its score is
``e^{\eta_A} \approx 0.64``.

### Who was still waiting?

The model never needs ``h_0(t)``. Instead, it asks one question each time an order
fills: *of all the orders still waiting, how likely was it that this one filled?*

The orders still waiting at time ``t_i`` are called the *risk set*,

```math
R_i = \{ j : t_j \geq t_i \}.
```

Right-censored orders are in the risk set for as long as they were being watched, so
they help the model even though they never fill. Let ``w_j = e^{\eta_j}`` and
``S_i = \sum_{j \in R_i} w_j``. Then the chance that order ``i`` was the one to fill is
``w_i / S_i``.

For our example:

| Order filled | Waiting at that time | ``S_i`` | Chance it was this one, ``w_i / S_i`` |
|:------------:|:--------------------:|:-------:|:-------------------------------------:|
| A (8 s)      | A, B, C, D, E, F, G, H | 2.11  | 0.64 / 2.11 = 0.30 |
| B (12 s)     | B, C, D, E, F, G, H    | 1.47  | 0.37 / 1.47 = 0.25 |
| C (18 s)     | C, D, E, F, G, H       | 1.10  | 0.32 / 1.10 = 0.29 |
| F (30 s)     | F, G, H                | 0.34  | 0.15 / 0.34 = 0.44 |
| H (45 s)     | H                      | 0.09  | 0.09 / 0.09 = 1.00 |

### The partial likelihood and the loss

Multiplying the five chances gives the *partial likelihood*,

```math
0.30 \times 0.25 \times 0.29 \times 0.44 \times 1.00 \approx 0.0096.
```

A larger value means the model explains the observed order of fills better. The
``\beta`` that makes it as large as possible is the best fit to the data.

Optimization algorithms minimize, so the package works with the negative log of this
number, the *loss*. For our example, ``-\log(0.0096) \approx 4.65``. In general,

```math
\ell(\beta) = \sum_{i : \delta_i = 1} \left[ \log S_i - \eta_i \right],
```

where the sum is over the orders that filled. Orders D, E and G have no term of their
own. They only appear inside the ``S_i``.

This package evaluates ``\ell(\beta)`` and its derivatives. It does not find the best
``\beta`` itself. That is the job of an optimization algorithm, which calls the
functions below.

**Gradient**

```math
\nabla \ell(\beta) = \sum_{i : \delta_i = 1}
    \left[ \frac{\sum_{j \in R_i} w_j x_j}{S_i} - x_i \right]
```

**Hessian**

```math
\nabla^2 \ell(\beta) = \sum_{i : \delta_i = 1}
    \left[ \frac{\sum_{j \in R_i} w_j x_j x_j^T}{S_i}
    - \frac{\left(\sum_{j \in R_i} w_j x_j\right)
    \left(\sum_{j \in R_i} w_j x_j\right)^T}{S_i^2} \right]
```

### Ties (Breslow convention)

Several observations can have the same time. When more than one event happens at the
same time, we do not know in which order they happened. The *Breslow convention*
treats all events at that time the same way: each one is compared to the same risk set,
``R_i = \{ j : t_j \geq t_i \}``, which includes every observation tied with it. Each
event still contributes its own term to the sums above. This is the formula above with
no change, and the code shares one value of ``S_i`` (and the matching sums) across tied
times.

### Subsets of observations (`batch`)

The terms of the sums above can be evaluated for only some of the observations by
passing `batch`, a list of row numbers. Only the terms of the observations in `batch`
are summed, but the risk sets ``R_i`` and the totals ``S_i`` always use *all*
observations, so each term is exact. Right-censored observations in `batch` add
nothing. The row numbers refer to the order of `problem.resp`, which is sorted by time,
and not to the order in which the data was supplied.

!!! note
    A sum over part of the terms is not the full objective. If an algorithm needs an
    estimate of the full gradient, multiply the result of a random batch by
    `num_obs / length(batch)`.

### Example

The following reproduces the limit order example from above.

```julia
using OptimizationProblems

# Responses are pairs (time, event observed?), one feature column per parameter.
resp = [(8.0, true), (12.0, true), (18.0, true), (20.0, false),
    (24.0, false), (30.0, true), (36.0, false), (45.0, true)]
feat = [5.0 2.0; 10.0 5.0; 15.0 4.0; 15.0 6.0;
    20.0 7.0; 20.0 9.0; 25.0 10.0; 25.0 12.0]

problem = CoxRegression(resp=resp, feat=feat)
store = allocate(problem, hess=true)

x = [-0.05, -0.10]   # the coefficients beta

obj!(problem, store=store, x=x)    # store[:obj] is about 4.648
grad!(problem, store=store, x=x)
hess!(problem, store=store, x=x)

# Evaluate using only some of the observations
obj!(problem, store=store, x=x, batch=1:4)

# A randomly generated problem
problem = CoxRegression(Float64, num_param=3, num_obs=100)
```

The data is sorted by time when the problem is built, so the order in which you supply
the observations does not matter.

### What is not included

Estimating the baseline hazard ``h_0(t)`` after ``\beta`` has been fitted is not part
of this package yet. The functions here are enough to fit ``\beta``, which is what
tells us how each feature changes the speed of the event.