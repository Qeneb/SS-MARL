# 3 Problem Formulation

We formulate the safe MARL problem as a Constrained Markov Game (CMG) $\\langle \\mathbf{N}, S, \\mathbf{A}, P, \\rho_0, R, \\gamma, \\mathbf{C}, \\mathbf{c}, \\gamma_c \\rangle$, where:
- $\\mathbf{N} = \\{1, 2, ..., n\\}$ is the set of agents
- $S$ and $\\mathbf{A} = \\prod_{i=1}^n A_i$ stand for the state space and the joint action space, respectively
- $P: S \\times \\mathbf{A} \\times S \\to \\mathbb{R}$ is the state transition function
- $\\rho_0$ is the initial state distribution
- $R: S \\times \\mathbf{A} \\to \\mathbb{R}$ is the joint reward function
- $\\mathbf{C} = \\{C_i^j: S \\times A_i \\to \\mathbb{R} | i \\in \\mathbf{N}, 1 \\leq j \\leq m_i\\}$ is the set of cost functions, each agent $i$ has $m_i$ cost functions
- $\\mathbf{c} = \\{c_i^j: \\mathbb{R} | i \\in \\mathbf{N}, 1 \\leq j \\leq m_i\\}$ is the set of corresponding cost-constraining values
- $\\gamma, \\gamma_c \\in [0, 1)$ represent the discount factor of rewards and costs, respectively

At time step $t$, agents are in state $S^t$, and agent $i$ takes action $A_i^t$ according to its policy $\\pi_i(A_i^t | S^t)$, leading to a joint policy $\\bm{\\pi}(\\bm{A}^t | S^t) = \\prod_{i=1}^n \\pi_i(A_i^t | S^t)$.

In this paper, we consider a fully cooperative setting where all agents share the same reward function. The objective is to maximize the total reward while also trying to satisfy each agent's safety constraints:

$$
\\max_{\\bm{\\pi}} J(\\bm{\\pi}) \\triangleq \\mathbb{E}_{S^0 \\sim \\rho_0, \\bm{A}^{0:\\infty} \\sim \\bm{\\pi}} \\left[ \\sum_{t=0}^{\\infty} \\gamma^t R(S^t, \\bm{A}^t) \\right]
$$

subject to:

$$
J_{c,i}^j(\\bm{\\pi}) \\triangleq \\mathbb{E}_{S^0 \\sim \\rho_0, A_i^{0:\\infty} \\sim \\pi_i} \\left[ \\sum_{t=0}^{\\infty} \\gamma_c^t C_i^j(S^t, A_i^t) \\right] \\leq c_i^j, \\quad \\forall i \\in \\mathbf{N}, 1 \\leq j \\leq m_i
$$
(Equation 1)

The joint policies that satisfy the constraints in Equation 1 are referred to as **feasible**. The following definitions are based on the reward function; the cost version definitions are similar (Variables of the cost version are denoted with the subscript 'c').

We can define the multi-agent advantage ($\\mathcal{A}$) function based on the multi-agent state-action value ($Q$) function. Here, $i_{1:h}$ and $j_{1:k}$ are two disjoint subsets of the set $\\mathbf{N}$, and $-i_{1:h}$ denotes the complement of $i_{1:h}$ with respect to $\\mathbf{N}$.

$$
\\mathcal{A}_{\\bm{\\pi}}^{i_{1:h}}(S, \\bm{A}_{j_{1:k}}, \\bm{A}_{i_{1:h}}) \\triangleq Q_{\\bm{\\pi}}^{j_{1:k} \\cup i_{1:h}}(S, \\bm{A}_{j_{1:k}} \\cup \\bm{A}_{i_{1:h}}) - Q_{\\bm{\\pi}}^{j_{1:k}}(S, \\bm{A}_{j_{1:k}})
$$
(Equation 2)

Subsequently, we can define the joint surrogate return, where $\\bm{\\pi}, \\hat{\\bm{\\pi}}, \\bar{\\bm{\\pi}}$ represent three different joint policies:

$$
L_{\\bm{\\pi}}^{i_{1:h}}(\\hat{\\bm{\\pi}}_{i_{1:h-1}}, \\bar{\\pi}_{i_h}) \\triangleq \\mathbb{E}_{S \\sim \\rho_0, \\bm{A}_{i_{1:h-1}} \\sim \\hat{\\bm{\\pi}}_{i_{1:h-1}}, A_{i_h} \\sim \\bar{\\pi}_{i_h}} [\\mathcal{A}_{\\bm{\\pi}}^{i_h}(S, \\bm{A}_{i_{1:h-1}}, A_{i_h})]
$$
(Equation 3)

We assume that the joint policy after $k$ updates is $\\bm{\\pi}^k = \\{\\pi_1^k, \\pi_2^k, ..., \\pi_n^k\\}$, and $\\bm{\\pi}_{i_{1:h}}^k$ represents the subset of $\\bm{\\pi}^k$ for which the subscripts are in $i_{1:h}$. The joint policy can be improved if each agent in $i_{1:h}$ sequentially solves the following optimization problem:

$$
\\pi_{i_h}^{k+1} = \\arg\\max_{\\pi} L_{\\bm{\\pi}^k}^{i_{1:h}}(\\bm{\\pi}_{i_{1:h-1}}^{k+1}, \\pi) - \\nu D_{KL}^{max}(\\pi, \\pi_{i_h}^k)
$$

subject to:

$$
D_{KL}^{max}(\\pi_{i_h}^k, \\pi) \\leq \\delta_{i_h}, \\quad J_{c,i_h}^j(\\bm{\\pi}_{i_{1:h-1}}^k \\cup \\pi) \\leq c_{i_h}^j, \\forall j = 1, ..., m_{i_h}
$$
(Equation 4)

Inspired by [6] and [12], it can be proven that the joint policy will be improved monotonically while satisfying the cost constraints by following the sequential update process in Equation 4. Detailed proofs are given in the appendix.
