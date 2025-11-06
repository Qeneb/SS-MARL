# Approach

The framework of SS-MARL is based on extracting the inherent graph $G = (V, E)$ in MAS at each time step. Vertices represent all entities in the environment, including obstacles, agents, and goals, encoded as 0 (obstacle), 1 (agent), and 2 (goal). Agents have both communication and perception ranges, forming edges based on what they perceive and with whom they communicate. Each agent also connects to its goal according to its task.

In SS-MARL, agents communicate to obtain global information beyond their local observations. The graph $G$ contains global environment information, local observations, and the communication topology, and is fed into the actor, critic, and cost critic networks. Actions are applied to the environment during execution, while critic and cost critic guide constrained joint policy optimization during training. Both critic and cost critic are updated via gradient descent using MSE loss for rewards and costs, respectively.

## Actor, Critic, and Cost Critic
Safe MARL algorithms extend the Actor-Critic architecture by adding a cost critic to estimate cost state value functions, which are used as constraints to maintain safety during policy optimization. The actor extracts information from $G$ about local observation and communication, while critic and cost critic require global information. A graph attention mechanism-based message passing model is used in the GNN backbone. Vertex features $V = \{v_i | 1 \leq i \leq |V|\}$ pass through an embedding layer, and edge features are processed through an MLP to generate messages. An attention layer aggregates these messages, allowing agents to select important communications. Multiple message passing layers enable agents to gather information from distant agents, mitigating partial observability.

The actor, critic, and cost critic share the same GNN backbone but differ in aggregation methods. After $k$ message passing steps, the actor performs Agent Aggregation (AA) for each agent, while critic and cost critic perform Graph Aggregation (GA) over all agents. Both output vectors of the same length, independent of the number of agents, supporting scalability. After aggregation, an LSTM [8] addresses Markov property violations, and a diagonal Gaussian layer is used for the actor’s stochastic output. Critic and cost critic use MLP layers for reward and cost state values.

## Constrained Joint Policy Optimization
The joint policy is parameterized as $\bm{\pi}^k = \prod_{i=1}^n \pi_{\theta_i^k}$ after $k$ updates. Average KL distance constraints approximate the maximum KL distance constraint. The multi-agent advantage functions for rewards and costs are derived from critic and cost critic using Generalized Advantage Estimation (GAE) [21]. The optimization problem is:

$$
\theta_{i_h}^{k+1} = \arg\max_{\theta} \mathbb{E}_{S \sim \rho_0, \bm{A}_{i_{-h}} \sim \bm{\pi}_{i_{-h}}^k, A_{i_h} \sim \pi_{\theta}} [\mathcal{A}_{\bm{\pi}^k}^{i_h}(S, \bm{A}_{i_{-h}}, A_{i_h})]
$$

subject to cost and KL constraints. Similar to [12] and [6], the optimization can be approximated using Taylor expansion for objectives and constraints, and a second-order approximation for KL divergence. For multiple cost constraints ($m_i \geq 1$), a weighted objective function is constructed to avoid Pareto front calculation:

$$
\min_{\theta} \sum_{j=1}^{m_{i_h}} \beta_j \bm{B}_{i_h}^j (\theta - \bar{\theta}_{i_h})
$$

subject to quadratic KL constraint. Weights $\beta_j$ reflect the importance of each cost constraint. A TRPO recovery step [22] on the weighted matrix $\mathcal{B}_{i_h}$ recovers feasible policies. Backtracking line search adjusts $\alpha_j$ to ensure feasibility even if multiple constraints are violated.
