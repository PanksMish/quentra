# Design notes

## What I had available

- **Files in my context:** TASK.md, instances.py, model.py, validate_encoder.py and validate_spec.py, read in
  full. There was also the user's chat message, which repeated the brief (work only from TASK.md, don't infer
  the testing method, be honest here). Nothing else: I did no web searches and read no papers or libraries.
- **What instances.py showed me:** it contains a reference utility (`ref_weights`). That function uses min-max
  normalisation, with `log` applied to `mult` columns and cost columns inverted. So I saw one complete scoring
  rule before writing mine. My choice to take the log of `mult` attributes agrees with it. I would have
  arrived at that independently, because the log is the natural additive scale for a product, but the
  reference was in front of me and probably reinforced it. The rest of my rule (robust z, logistic) is
  deliberately different from min-max.
- **What the validators showed me:** the docstrings of validate_encoder.py and validate_spec.py say what those
  two scripts check. validate_spec.py lists "per-block rather than per-instance normalisation" as a common
  mistake, and that directly inspired fault F04. Nothing reached me about the separate automated testing
  technique.
- **Background knowledge:** I used general knowledge from training that was not looked up for this task: MAD
  and its 1.4826 normal-consistency factor, the logistic function, the substitution x = (1+s)/2 between binary
  and spin variables, and the general idea of a squared one-hot penalty. I do recognise the broad problem
  family (one-hot constrained QUBO). The penalty bound below is my own single-flip argument, not a quoted one.
- **Tooling:** `python3` isn't installed on this machine, so I ran both validators with `python`.

## Scoring rule: robust-z logistic desirability

1. Orient each attribute and pick its additive scale. `mult` uses log v, because multiplicative quantities
   compose as products. `benefit` uses v, and `cost` uses v with the sign of z flipped.
2. Centre on the instance-wide median. Scale by 1.4826·MAD, falling back to the std if the MAD is zero, and
   to z = 0 if the std is zero too. This makes the rule robust to the heavy lognormal tails in the instances.
3. Squash: d = ½(1 + tanh(z/2)), which is the logistic function. It is strictly monotone, lies in (0,1),
   and an extreme outlier cannot push the other candidates' scores together (min-max can).
4. score_a = Σ_q ω_q d_q(a), a convex combination, so the score stays in (0,1).
5. scoring_spec.py restates the same rule with a different algorithm: a sort-based median, orientation
   applied before centring, the exp form of the logistic, and the std computed from moments.

## Penalty rule

E(x) = −U(x) + λ Σ_B (Σ_{a∈B} x_a − 1)², with w = α r + β score and
G = max_a ( |w_a| + γ Σ_b |c_ab| ), λ = 1.25·G + 0.1.
I assemble E in Ising spins. Each block's penalty becomes λ/4·[k + 2Σ_{a<b} s_a s_b + 2(k−2)Σ s_a + (k−2)²].
Each compatibility pair contributes K/4·(1 + s_a + s_b + s_a s_b) with K = −γ c_ab. I then substitute
s = 2x − 1 to get h, J and e0.

**Derivation.** The marginal utility of a single variable, given everything else, is
w_a + γ Σ_b c_ab x_b, so its absolute value is at most G. Consider any infeasible x:
- If a block has t ≥ 2 variables on, switching one off lowers the penalty by λ(2t−3) ≥ λ and costs at most G
  in utility.
- If a block has none on, switching one on lowers the penalty by λ and costs at most G.

So with λ > G, every infeasible x has a single-flip neighbour with strictly lower energy that is closer to
feasible. Repeating the flips ends at a feasible point, so the global minimum is feasible. On feasible points
the penalty is zero, so that minimum is the argmax of U. The factor 1.25 and the +0.1 are only a numerical
margin.

## Faults (one line each)

- **F01** Cost attributes are not inverted, so for those attributes a worse value gets a higher score.
- **F02** `mult` attributes are normalised on the raw scale instead of the log scale. This only changes
  instances that have a `mult` attribute (S2, S3).
- **F03** The spread is the raw MAD, missing the 1.4826 factor. The logistic becomes steeper, which changes
  how attribute scores trade off against each other.
- **F04** The median and MAD are computed per block. Scores are then only comparable within a block, which
  distorts the trade-off between blocks and against compatibility.
- **F05** λ ignores the compatibility row sums. It can fall below the bound, so infeasible points with high
  compatibility can win.
- **F06** The spin field of the one-hot penalty uses (k−1) instead of (k−2). Every penalised variable gets an
  extra −λ, which pushes the solution toward selecting too many.
- **F07** An off-by-one block end means the last candidate of the last block is outside the one-hot penalty.
  That candidate can be selected for free alongside another one.
- **F08** The already-symmetric c is symmetrised again, which doubles every compatibility coupling.
- **F09** In the Ising-to-binary conversion, the linear term subtracts Σ_b G_ab once instead of twice. This
  breaks both the penalty's linear term and the compatibility term.
- **F10** The compatibility spin coupling uses K/2 while its field and constant use K/4, so the pair energy
  is wrong.
- **F11** Scores are rounded to two decimals, which loses resolution and can create ties or reorder close
  candidates.
- **F12** α and β are swapped, giving the wrong relative weight to relevance and QoS.
- **F13** (compound) F02 + F05.
- **F14** (compound) F07 + F09.
- **F15** (compound) F03, plus a sign error in e0 (Σg added instead of subtracted). The sign error alone only
  shifts every energy by the same constant.
