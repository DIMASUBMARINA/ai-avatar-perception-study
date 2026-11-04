# 4. Experimental Results & Discussion

In this section, we present the empirical evaluation of student recognition accuracy and cognitive error dynamics when distinguishing AI-generated avatars from authentic photographs under strictly controlled viewing constraints.

## 4.1 Perceptual Performance and Hypothesis Testing

We evaluate classification performance using Overall Accuracy ($\text{Acc}$), alongside Signal Detection Theory sensitivity ($d'$). As summarized in Table 1, restricting visual exposure to $t = 3\text{s}$ leads to a noticeable degradation in human discrimination ability.

$$\text{Acc} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}} \times 100\% \quad (1)$$

Under unrestricted viewing ($t = \infty$), participants achieved near-perfect visual recognition ($\text{Acc} = 100.00 \pm 0.00\%$, $d' = 1.35 \pm 0.20$), outperforming automated benchmarks such as CNNDetector ($\text{Acc} = 88.50\%$). However, under the 3-second rapid exposure constraint ($t = 3\text{s}$), mean detection accuracy dropped to $75.00 \pm 18.24\%$ ($d' = 1.05 \pm 0.31$), confirming the statistical decay predicted by Hypothesis $H_{1,1}$.

### Table 1: Quantitative Baseline Comparison across Viewing Conditions
| Condition / Model | Exposure ($t$) | Acc (%) $\uparrow$ | FPR (%) $\downarrow$ | FNR (%) $\downarrow$ | $d'$ $\uparrow$ | RT (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Random Guessing | — | 50.00 | 50.00 | 50.00 | 0.00 | — |
| CNNDetector (SOTA) | Batch | *88.50* | *11.20* | *11.80* | *1.21* | — |
| Human (3s Constraint) | $t = 3\text{s}$ | 75.00 ± 18.24 | 25.00 ± 18.24 | 25.00 ± 18.24 | 1.05 ± 0.31 | *1138.75* ± 182.24 |
| Human (Unrestricted) | $t = \infty$ | **100.00** ± 0.00 | **0.00** ± 0.00 | **0.00** ± 0.00 | **1.35** ± 0.20 | 3650.00 ± 777.82 |

## 4.2 Cognitive Error Dynamics and Response Latency

To analyze the cognitive mechanisms underlying time-pressured classification, we compute the False Positive Rate ($\text{FPR}$) and False Negative Rate ($\text{FNR}$):

$$\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}} \times 100\%, \quad \text{FNR} = \frac{\text{FN}}{\text{TP} + \text{FN}} \times 100\% \quad (2)$$

Response latency accelerated significantly under time pressure ($1138.75 \pm 182.24\text{ ms}$ vs. $3650.00 \pm 777.82\text{ ms}$; Mann-Whitney $U = 0.0$, $p = 0.0444$). Both $\text{FPR}$ and $\text{FNR}$ expanded symmetrically to $25.00 \pm 18.24\%$ under the 3-second limit, indicating that brief exposure degrades feature extraction capacity broadly rather than biasing decision thresholds toward systemic hyper-trust or hyper-skepticism.