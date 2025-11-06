# 4 Approach

The framework of SS-MARL is shown in Figure 1. We extract the inherent graph $G:(V,E)$ in MAS at time $t$. The vertices of the graph are all entities in the environment, including obstacles, agents, and corresponding goals. We use encoding to represent the type of vertices (0: obstacle, 1: agent, 2: goal). Every agent has a communication range and a perception range. Agents can perceive other agents and obstacles within their perception range, forming unidirectional edges from the perceived entities to themselves. Within their communication range, agents can communicate bidirectionally with other agents. Additionally, each agent can form a unidirectional connection edge with its goal according to its task. The detailed definitions of vertices and edges in graph $G$ are provided in Table 1.

**Table 1: Definitions of edges and vertices.** $\\mathbf{S}$ represents the state of the entity. For the double integrator model, it consists of position and velocity.

| Edge Type | Source Vertex | Target Vertex | Edge Features |
|-----------|---------------|---------------|---------------|
| Obstacle-Agent | 0 | 1 | $[\\mathbf{S}_0 - \\mathbf{S}_1]$ |
| Goal-Agent | 2 | 1 | $[\\mathbf{S}_2 - \\mathbf{S}_1]$ |
| Agent 0-Agent 1 | 1(Agent 0) | 1(Agent 1) | $[\\mathbf{S}_{10} - \\mathbf{S}_{11}]$ |
| | 1(Agent 1) | 1(Agent 0) | $[\\mathbf{S}_{11} - \\mathbf{S}_{10}]$ |

In the original Dec-POMDPs setting, there is no communication between agents, and agents can only make decisions based on their local observations. However, in SS-MARL, due to the communication among agents, every agent can obtain more global information beyond their local observations by communicating with neighboring agents. In SS-MARL, we focus on solving the problem of how agents can efficiently obtain global information beyond local observations through communication with other agents.

Besides, graph $G$ not only contains the global information of the environment but also includes the local observations of all agents and the communication topology. It is fed into the actor, critic, and cost critic, each of which outputs actions, reward state values, and cost state values, respectively. During the execution phase, actions are directly applied to the environment. In the training phase, critic and cost critic are used to guide constrained joint policy optimization. Meanwhile, the critic and the cost critic are updated via gradient descent using the mean squared error (MSE) loss of the temporal difference error, for rewards and costs respectively.

## 4.1 Actor, Critic and Cost Critic

Safe MARL algorithms extend the Actor-Critic architecture of MARL by incorporating an additional cost critic component. Cost critic is designed to estimate the cost state value functions. It plays a pivotal role in constrained joint policy optimization by serving as cost constraints, ensuring that the joint policy is optimized in a manner that maintains safety.

The actor needs to extract information from graph $G$ that includes both local observation and communication details of agents, while the critic and cost critic require global information from $G$. Here, we employ a graph attention mechanism-based message passing model to achieve this. In the GNN backbone, vertex features $V=\\{v_i|1\\leq i\\leq|V|\\}$ first pass through an embedding layer $f_{\\theta_1}$ to generate embedding vectors. Then, for each connected edge $\\{i,j\\}$, the edge features $e_{ij}\\in E$ and source vertex features are concatenated with target vertex features and processed through a MLP $f_{\\theta_2}$ to generate a message, i.e., $m^k_{ij}=f_{\\theta_2}(\\text{concat}(f_{\\theta_1}(v^k_i),e_{ij},f_{\\theta_1}(v^k_j)))$. Subsequently, an attention layer aggregates these messages: $v^{k+1}_i=\\sum_{j\\in\\mathcal{N}(i)}\\text{softmax}(f_{\\theta_3}(m^k_{ij}))\\times f_{\\theta_4}(m^k_{ij})$. Here, $\\text{softmax}(f_{\\theta_3}(m^k_{ij}))$ is referred to as the attention weight, a number between 0 and 1, representing the importance of the communication or observation between entity $i$ and entity $j$. The attention mechanism allows agents to select messages from connected edges based on their importance. We use multiple such message passing layers to enable agents to obtain information from more distant agents, mitigating the impact of partial observability. The specific message passing process is shown in Figure 2. It is worth noting that the embedding layer $f_{\\theta_1}$ is used to standardize vertex features dimension solely during the initial message passing and is not required for subsequent message passing.

**Figure 2:** Visual Representation of message passing and aggregations in GNN. (Note: The embedding layer during the initial message passing is not shown in the above figure)

The actor, critic and cost critic share the same GNN backbone, but they differ in the aggregation methods. After $k$ message passing, graph $G$ becomes $G^k:(V^k,E),V^k=\\{v^k_i|1\\leq i\\leq|V|\\}$. $V^k_{\\text{agent}}\\subset V^k$ represents the subset of all agent vertices. The actor performs **Agent Aggregation** (AA), which aggregates observation and communication related to a single agent. For agent $i$, agent aggregation selects the vector of the vertex corresponding to agent $i$ from $V^k_{\\text{agent}}$ as output. The critic and the cost critic perform **Graph Aggregation** (GA), which aggregates the vertices of all agents by passing $V^k_{\\text{agent}}$ through an attention layer, i.e., $X=\\sum_{v\\in V^k_{\\text{agent}}}\\text{softmax}(f_{\\theta_5}(v))\\times f_{\\theta_6}(v)$. It is worth noting that, although GA aggregates more environment information than AA, both have output vectors of the same length. This length is independent of the number of agents, which also supports the scalability of SS-MARL.

After the aggregation process, the actor, critic and cost critic all require an LSTM [8] to address the challenges associated with violations of the Markov property in the environment. Subsequently, a diagonal Gaussian layer is utilized for the actor's stochastic output. For the critic and the cost critic, a MLP layer is engaged to compute and output the reward state value and the cost state value, respectively.

## 4.2 Constrained Joint Policy Optimization

As shown in Equation 4, it is feasible to update the joint policy with cost constraints. In practical implementation, we parameterize the joint policy $\\bm{\\pi}^k=\\prod_{i=1}^n\\pi_{\\theta_i^k}$ after $k$ updates and use average KL distance constraints derived from random sampling to approximate the maximum KL distance constraint. Thus, the optimization problem can be simplified to Equation 5. The multi-agent advantage functions for rewards and costs can be derived from the critic and the cost critic, respectively, using Generalized Advantage Estimation (GAE) [21].

$$
\\theta^{k+1}_{i_h}=\\arg\\max_{\\theta}\\mathbb{E}_{S\\sim\\rho_0,\\bm{A}_{i_{-h}}\\sim\\bm{\\pi}^{k}_{i_{-h}},A_{i_h}\\sim\\pi_{\\theta}}[\\mathcal{A}_{\\bm{\\pi}^k}^{i_h}(S,\\bm{A}_{i_{-h}},A_{i_h})]
$$

subject to:

$$
\\text{s.t. }J_{\\text{c},i_h}^j(\\bm{\\pi}^k)+\\mathbb{E}_{S\\sim\\rho_0,A_{i_h}\\sim\\pi_{\\theta}}[\\mathcal{A}_{\\text{c},\\bm{\\pi}^k}^{i_h,j}(S,A_{i_h})]\\leq c^j_{i_h},\\forall j=1,\\ldots,m_{i_h},\\text{ and }\\bar{D}_{\\text{KL}}(\\pi_{\\theta^k_{i_h}},\\pi_{\\theta})\\leq\\delta
$$
(Equation 5)

Similar to [12] and [6], Equation 5 can be approximated using a first-order Taylor expansion for the objective function and cost constraints, and a second-order approximation for the KL divergence constraint, as shown below:

$$
\\theta^{k+1}_{i_h}=\\arg\\max_{\\theta}(\\bm{G}_{i_h})(\\theta-\\theta^k_{i_h})
$$

subject to:

$$
\\text{s.t. }D^j_{i_h}+(\\bm{B}^j_{i_h})(\\theta-\\theta^k_{i_h})\\leq 0,\\forall j=1,\\ldots,m_{i_h},\\text{ and }\\frac{1}{2}(\\theta-\\theta^k_{i_h})^T\\bm{E}_{i_h}(\\theta-\\theta^k_{i_h})\\leq\\delta
$$
(Equation 6)

Here, $\\bm{G}_{i_h}$ is the gradient of the objective of agent $i_h$, $\\bm{B}^j_{i_h}$ is the gradient of $j$th cost constraint of agent $i_h$, $\\bm{E}_{i_h}$ is the Hessian matrix of the average KL distance of agent $i_h$. Subsequently, a trust-region based dual method can be employed to solve Equation 6.

However, the approximation may result in an infeasible policy $\\bar{\\theta}_{i_h}$. References [1] and [6] address this issue only when $m_i=1,\\forall i\\in\\bm{N}$. We now propose a solution for the case when $m_i\\geq 1$. This involves a multi-objective optimization problem to reduce multiple cost values. To avoid calculating the complex Pareto front, we construct a weighted objective function, as shown below:

$$
\\min_{\\theta}\\sum_{j=1}^{m_{i_h}}(\\beta_j\\bm{B}^j_{i_h})(\\theta-\\bar{\\theta}_{i_h})
$$

subject to:

$$
\\text{s.t. }\\frac{1}{2}(\\theta-\\bar{\\theta}_{i_h})^T\\bm{E}_{i_h}(\\theta-\\bar{\\theta}_{i_h})\\leq\\delta
$$
(Equation 7)

The weight $\\beta_j$ describes the importance of cost constraints. Constraints that significantly exceed their target values require higher weights, while those that meet the target values do not need reduction and should have a weight of zero.

$$
\\beta_j=\\begin{cases}
\\frac{\\exp(P_j)}{\\sum_{P_q>0}\\exp(P_q)} & \\text{, }P_j>0\\\\
0 & \\text{, }P_j\\leq 0
\\end{cases},\\quad P_j=J^j_{\\text{c},i_h}(\\bm{\\pi}_{\\bar{\\theta}_{i_h}})-c^j_{i_h}
$$
(Equation 8)

To solve Equation 7, we can use a TRPO recovery step [22] on weighted matrix $\\mathcal{B}_{i_h}=\\sum_{j=1}^{m_{i_h}}\\beta_j\\bm{B}^j_{i_h}$ to recover the feasible policy, as shown below:

$$
\\theta^{k+1}_{i_h}=\\theta^k_{i_h}-\\alpha_j\\sqrt{\\frac{2\\delta}{(\\mathcal{B}_{i_h})(\\bm{E}_{i_h})^{-1}(\\mathcal{B}_{i_h})^T}}(\\bm{E}_{i_h})^{-1}(\\mathcal{B}_{i_h})^T
$$
(Equation 9)

$\\alpha_j$ is adjusted through backtracking line search. Thus, even if the infeasible policy violates multiple constraints, it can still be recovered to a feasible policy by a recovery step.
