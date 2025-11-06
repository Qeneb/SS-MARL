# Experiments

We conduct simulation experiments in the Multi-agent Particle Environment (MPE), modified to facilitate safe MARL algorithms. The cooperative navigation task is used to validate SS-MARL, where each agent must reach its goal while avoiding collisions. Collisions are modeled as a cost, and fewer collisions indicate higher safety. All agents share the same cost constraint value $c_i = c$.

## Safety Analysis

Experiments are performed in a fixed scenario with two agents and two obstacles, training under two representative values of $c$. Results show that average costs per agent converge to their expected upper bounds. Trajectories with $c=1$ are longer but safer than those with $c=6$, as a higher upper bound allows more exploration of unsafe states. The reward curves confirm that a smaller upper bound leads to slower but safer exploration.

SS-MARL achieves a balance between safety and optimality by tuning cost constraint parameters. It can be configured for different safety requirements in MAS tasks.

## Comparative Experiments

Comparative experiments are conducted in square-shaped scenarios with $n$ agents and $n$ obstacles, with world size $4\sqrt{n/3}$. Initial positions and goals are randomly generated to avoid conflicts. Experiments use $n=3,6,9$ for different complexity levels. Algorithms compared include RMAPPO [26], RMACPO [6], and InforMARL [16]. RMACPO and RMAPPO have fixed-size input and access to global information, while SS-MARL and InforMARL use local observation and communication radius of 1.

Reward functions for SS-MARL and RMACPO are $r = r_{dist} + r_{goal}$, while RMAPPO and InforMARL add a collision penalty $r_{collision}$: $r = r_{dist} + r_{goal} + r_{collision}$. Safety parameters for SS-MARL and RMACPO set cost constraint upper bounds to 1. RMAPPO and InforMARL ensure safety by setting $r_{collision} = -r_{goal}/2$. Policy parameter sharing (PS) and non-sharing (NPS) are used for SS-MARL and RMACPO.

Results show SS-MARL(PS) converges faster than SS-MARL(NPS), and policy sharing enhances sampling efficiency. InforMARL also uses policy sharing and converges slightly faster than SS-MARL(PS), but SS-MARL achieves lower cost values, especially in complex scenarios. SS-MARL outperforms RMACPO in cost metrics and RMAPPO in reward convergence. In complex scenarios, RMAPPO fails to converge.

Final policy results show SS-MARL(PS) has significant advantages in reward, cost, and success rate. For $n=9$, other algorithms fail to achieve positive rewards, while SS-MARL succeeds and satisfies cost constraints.

## Scalability Experiments

To test scalability, models trained with $n=3$ are zero-shot transferred to larger $n$ scenarios and compared with InforMARL [16] and TEM [7]. Episode length is extended to 200 steps for large $n$ (up to 96 agents). During testing, the communication and observation graph and attention weights dynamically adjust, balancing goal achievement and obstacle avoidance.

Results show SS-MARL demonstrates strong scalability, outperforming other methods in all metrics. A model trained with only 3 agents achieves over 90% success rate and maintains collision times per agent below 5 when scaled to 96 agents.
