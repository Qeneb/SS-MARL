# 5 Experiments

We conduct simulation experiments in the MPE, and we have modified it to facilitate safe MARL algorithms. We selected the cooperative navigation task to validate the performance of SS-MARL, where each agent is required to reach its own goal while avoiding collisions with other entities in the environment. The number of collisions among agents is modeled as a cost, with fewer collisions indicating higher safety level. Additionally, we assume that the corresponding $c_i$ in Equation 1 for each agent is the same value $c$, i.e., $c_i = c, \\forall i \\in \\bm{N}$. Due to page limitations, experiments on other cooperative tasks and the hardware implementation are shown in the appendix.

The subsequent experiments and analyses address three fundamental questions:

1. How does SS-MARL achieve a balance between safety and optimality?
2. To what extent does SS-MARL enhance performance compared to other MARL algorithms?
3. How scalable is SS-MARL in MAS?

## 5.1 SS-MARL Safety Analysis

As specified in Equation 1, the cost surrogate return is constrained by an upper bound parameter, denoted as $c$. This parameter plays an important role in balancing the safety and optimality of both the training policy and the final policy trained by SS-MARL. Accordingly, we designed our experiment as follows: within a fixed scenario featuring two agents and two obstacles. We then conduct training under two representative value of $c$ and analyze the results.

From Figure 4(c), it can be observed that the average costs per step per agent during the training phase gradually converges around their expected upper bounds, with an episode length of 100 steps. Figures 4(a) and 4(b) illustrate the trajectories of final policies trained with $c=1$ and $c=6$, respectively. It is evident that the trajectory of $c=1$ is noticeably longer but safer than that of $c=6$. This is because a higher upper bound allows agents a larger exploration space, particularly regarding unsafe states. With $c=1$, the agent could not even tolerate a single collision during the training phase, leading to a trajectory that is longer but less likely to result in collisions. Additionally, the reward curves in Figure 4(c) validate this analysis. The scenario with a smaller upper bound shows a slower convergence in its reward curve, indicating a more conservative but safer exploration process.

This experiment explains how SS-MARL balances safety and optimality. SS-MARL does not simply output the safest or the most optimal policy, it can achieve a balance between them by tuning adjustable parameters. Depending on the varying safety requirements of tasks within MAS, SS-MARL can be configured with different upper bounds for cost constraints to accomplish different tasks.

## 5.2 Comparative Experiments

**Table 2: Comparison of the testing performance of SS-MARL with baselines.** Repeat the testing 100 times and take the mean. The arrival of all agents at their goals is a success. S: success rate, ↑: larger is better, ↓: smaller is better.

| Algorithm | n=3 | | | n=6 | | | n=9 | | |
|-----------|---------|-------|--------|---------|-------|--------|---------|-------|--------|
| | Reward ↑ | Cost ↓ | S/% ↑ | Reward ↑ | Cost ↓ | S/% ↑ | Reward ↑ | Cost ↓ | S/% ↑ |
| SS-MARL(PS) | 2605.64 | 2.06 | 100 | 4891.89 | 4.11 | 93 | 3621.58 | 7.00 | 3 |
| SS-MARL(NPS) | 2469.47 | 3.90 | 100 | 3284.74 | 6.49 | 38 | -1471.68 | 8.50 | 0 |
| InforMARL | 2322.77 | 3.93 | 98 | 3476.85 | 11.65 | 52 | -3160.61 | 14.03 | 0 |
| RMACPO(PS) | 1481.70 | 7.72 | 87 | -588.07 | 23.52 | 0 | -3831.75 | 38.20 | 0 |
| RMACPO(NPS) | 576.97 | 8.04 | 10 | -1131.08 | 24.98 | 0 | -2929.34 | 20.03 | 0 |
| RMAPPO | 1243.81 | 10.42 | 96 | 603.29 | 13.87 | 6 | -1689.04 | 38.06 | 0 |

The comparative experiment will be conducted in square-shaped scenarios with $n$ agents and $n$ obstacles, with a world size of $4\\sqrt{n/3}$. Additionally, initial positions and goals of the agents and the positions of the obstacles in these scenarios are all randomly generated in a way that avoids conflicts. We selected $n=3,6,9$ to represent different levels of environmental complexity for conducting the experiments.

We select these algorithms for comparative experiments: RMAPPO, RMACPO, and InforMARL, where 'R' stands for the RNN-based versions of the algorithms. RMACPO and RMAPPO are algorithms with fixed-size input, both of which have access to global information. In contrast, SS-MARL and InforMARL both have an identical local observation and communication radius of 1.

In terms of the reward function, both SS-MARL and RMACPO have their reward functions set as $r=r_{dist}+r_{goal}$. Here $r_{dist}$ represents the reward that guides the agent towards the goal, typically the negative of the distance to the goal. $r_{goal}$ is a positive reward obtained when the agent reaches the goal. RMAPPO and InforMARL incorporate reward shaping to encourage obstacle avoidance by introducing an additional term, $r_{collision}$, which represents a penalty for collisions. Consequently, their reward function is defined as $r=r_{dist}+r_{goal}+r_{collision}$. Regarding safety parameters, SS-MARL and RMACPO set the upper bounds for their cost constraints, denoted as $c$, to 1. This means that the expected cost for an agent within one episode should not exceed 1. RMAPPO and InforMARL ensure safety by setting $r_{collision}=-r_{goal}/2$. It is worth noting that the setting of $r_{collision}$ here is a result of balancing safety and optimality. Based on our experiments, further increasing the penalty does not enhance safety but instead leads to the rewards failing to converge. Additionally, we establish control groups for SS-MARL and RMACPO with policy parameter sharing, labeled as 'PS'. This indicates that each agent shares the same actor network parameter. Conversely, 'NPS' represents that each agent possesses its own actor network.

From Figure 3, it is evident that in all three scenarios, the reward curves of SS-MARL(PS) converge much faster than those of SS-MARL(NPS), demonstrating that policy sharing greatly enhances sampling efficiency in cooperative tasks involving homogeneous agents. InforMARL also employs policy sharing, and its reward curve converges slightly faster than that of SS-MARL(PS). This is because SS-MARL incorporates some TRPO recovery steps when dealing with infeasible policies. These recovery steps only reduce the expected cost value, not aiming to increase the reward value. Consequently, SS-MARL requires more steps to achieve the same level of reward value. However, these recovery steps are crucial for ensuring safety. This importance is highlighted by the significantly lower cost values observed in SS-MARL compared to InforMARL during training. Particularly in the more complex scenario with $n=9$, the difference is even more pronounced. In terms of cost value metrics, SS-MARL performs slightly better than RMACPO. However, there is a significant difference in the convergence of rewards. SS-MARL, which utilizes GNN for agent communication, demonstrates a marked advantage in this regard. In contrast, RMAPPO performs even worse because the reward shaping approach fails to provide safety guarantees. Furthermore, in complex scenarios, RMAPPO cannot even achieve convergence in rewards.

Regarding the final policy, Table 2 shows that SS-MARL(PS) has a significant advantage in terms of reward value, cost value, and success rate. Notably, when $n=9$, other algorithms fail to achieve positive rewards, indicating that most agents do not reach their goals. On the contrary, SS-MARL not only obtains positive rewards but also satisfies the cost constraint.

## 5.3 Scalability Experiments

To test the scalability of SS-MARL, we selected the models that were trained with $n=3$ and zero-shot transfer to scenarios with larger $n$, and compared the results with those of two state-of-the-art methods: InforMARL and TEM. As the world size grows with larger $n$, the time required for an agent to reach the goal also increases. Since we will test on scenarios with a maximum $n=96$, to prevent the episode from being too short and causing agents to fail in completing the task, we extended the episode length to 200 steps.

**Figure 5:** Zero-shot transfer to $n=24$ using a model trained on scenarios with $n=3$, when the test episode (left) begins and (right) ends

During the testing phase, the graph that represents the agent's communication and observation undergoes dynamic changes. Concurrently, the attention weights associated with the communication and observation edges dynamically adjust. This adjustment helps to balance the motion towards the goal with the avoidance of local unsafe states. Figure 5 illustrates the testing scenario with $n=24$, using a model trained on scenarios with only $n=3$. The gray curves with gradient color represent the trajectories of the agents. These trajectories indicate that the agents not only complete global navigation tasks but also possess great local obstacle avoidance capabilities.

**Figure 6:** Comparison of the zero-shot transfer performance of SS-MARL and other baselines. Repeat the testing 100 times on every $n$ and take the mean. The model is trained on scenarios with $n=3$. R: average episode rewards per agent, C: average episode costs per agent, S: success rate.

From Figure 6, it is evident that SS-MARL demonstrates strong scalability, outperforming the other two methods in all metrics. Notably, the SS-MARL model trained with only 3 agents can achieve a success rate exceeding 90% and maintain collision times per agent below 5 when scaled up to 96 agents. These experimental results demonstrate the strong scalability of SS-MARL.
