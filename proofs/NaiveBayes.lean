import Std

namespace NaiveBayes

-- The two declarations may arrive in different orders. Given any sorted
-- permutations, adding a later batch in those slots gives the same counts
-- as training on the concatenated labels, even for initially absent classes.
theorem declared_class_counts (a b left right first later : List Nat)
    (same : a.Perm b) (l : left.Perm a) (r : right.Perm b)
    (ls : left.Pairwise (· ≤ ·)) (rs : right.Pairwise (· ≤ ·)) :
    left.map (fun k => first.count k + later.count k) =
      right.map (fun k => (first ++ later).count k) := by
  have order : left = right :=
    List.Perm.eq_of_pairwise (fun _ _ _ _ => Nat.le_antisymm) ls rs
      ((l.trans same).trans r.symm)
  simp [order, List.count_append]

-- For k copies of one token, class 7 scores (3/5)^k and the as-yet
-- unseen class 12 scores 3*(1/2)^k. Clear the common denominator 10^k.
-- The prior is applied once per document, not once per token.
theorem seventh_token (k : Nat) :
    if k < 7 then 6^k < 3 * 5^k else 3 * 5^k < 6^k := by
  split
  · next h =>
      have early : ∀ i : Fin 7, 6^i.val < 3 * 5^i.val := by decide
      exact early ⟨k, h⟩
  · next h =>
      obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt h)
      induction n with
      | zero => decide
      | succ n ih =>
        rw [Nat.add_succ, Nat.pow_succ, Nat.pow_succ]
        omega

-- Each class has n tokens, all different from those of the other class.
-- A single first-class word scores n+alpha versus 10^11*alpha after
-- dropping the common denominator. Use units of 10^(-12) for both fits.
theorem smoothing_switch (n : Nat) :
    (10^11 < n * 10^12 + 1 ↔ 1 ≤ n) ∧
    (10^11 * 100 < n * 10^12 + 100 ↔ 10 ≤ n) := by
  omega

-- Adding alpha to each count increases the multinomial denominator by
-- exactly alpha times the vocabulary size, including terms with count zero.
theorem smoothed_total (counts : List Nat) (alpha : Nat) :
    (counts.map (· + alpha)).sum = counts.sum + counts.length * alpha := by
  induction counts with
  | nil => simp
  | cons c cs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Nat.add_mul, Nat.one_mul]
    omega

-- With class counts 1 and 3 and alpha = 1/2, an unobserved category
-- gives class zero posterior (m+6)/(4*m+12) at vocabulary width m.
-- Forgetting a previous larger minimum raises this posterior.
theorem reserved_category_gap (narrow wide : Nat) (h : narrow < wide) :
    (wide+6)*(4*narrow+12) < (narrow+6)*(4*wide+12) := by
  have diff : (narrow+6)*(4*wide+12) + 12*narrow =
      (wide+6)*(4*narrow+12) + 12*wide := by grind
  omega

-- A changed cutoff applies only to the second batch. If the cutoff
-- increases, replaying both batches would lose exactly the old hits in
-- (low, high]. Smoothing adds a single pseudocount to either numerator.
theorem retained_hits (early later : List Nat) (low high alpha : Nat)
    (ordered : low ≤ high) :
    (early.filter (low < ·)).length + (later.filter (high < ·)).length + alpha =
    ((early ++ later).filter (high < ·)).length + alpha +
      (early.filter (fun x => decide (low < x ∧ x ≤ high))).length := by
  induction early with
  | nil => simp
  | cons x xs ih =>
    simp at ih
    by_cases a : low < x
    · by_cases b : high < x
      · simp [a, b, Nat.not_le.mpr b]
        omega
      · simp [a, b, Nat.le_of_not_lt b]
        omega
    · have b : ¬high < x := by omega
      simp [a, b, ih]

-- For one class, store the Bernoulli present/absent likelihood numerators.
-- The denominator is common to both outcomes of the same feature.
structure Term where
  seen : Bool
  yes : Nat
  no : Nat

def dense (t : Term) := if t.seen then t.yes else t.no
def numerator (t : Term) := if t.seen then t.yes else 1
def denominator (t : Term) := if t.seen then t.no else 1

-- If absence has zero mass, a present feature is required. The sparse
-- scorer visits only hits. No requirement remains exactly when every
-- such feature was visited.
theorem mandatory_hits (ts : List Term) :
    (ts.filter (fun t => t.seen && t.no == 0)).length =
      (ts.filter (fun t => t.no == 0)).length ↔
    ∀ t ∈ ts, t.no = 0 → t.seen = true := by
  induction ts with
  | nil => simp
  | cons t ts ih =>
    by_cases required : t.no = 0
    · cases h : t.seen
      · have bound : (ts.filter (fun t => t.seen && t.no == 0)).length ≤
            (ts.filter (fun t => t.no == 0)).length := by
          rw [← List.filter_filter]
          exact List.length_filter_le _ _
        simp [required, h]
        omega
      · simp [required, h, ih]
    · simp [required, ih]

-- Multiply the absent baseline by yes/no odds only for observed terms.
-- Clearing the denominators proves equality to visiting every feature.
theorem sparse_bernoulli (terms : List Term) :
    (terms.map dense).prod * (terms.map denominator).prod =
      (terms.map Term.no).prod * (terms.map numerator).prod := by
  induction terms with
  | nil => simp
  | cons t ts ih =>
    have term : dense t * denominator t = t.no * numerator t := by
      cases h : t.seen <;> simp [dense, denominator, numerator, h, Nat.mul_comm]
    simp only [List.map_cons, List.prod_cons]
    rw [Nat.mul_mul_mul_comm, term, ih]
    ac_rfl

end NaiveBayes

namespace TopicModels

-- A term occurring c times distributes that count over topics in
-- proportion to the products u*v of document and word expectations.
-- Clear their common normalizer. No rounding of token counts is needed.
theorem assignment_mass (products : List (Nat × Nat)) (c : Nat) :
    (products.map (fun (u,v) => c*u*v)).sum =
      c * (products.map (fun (u,v) => u*v)).sum := by
  induction products with
  | nil => simp
  | cons head tail ih =>
    rcases head with ⟨u,v⟩
    simp only [List.map_cons, List.sum_cons] at ih ⊢
    grind

-- Online learning at rate r/d retains a full copy of the symmetric
-- prior. Only the excess counts are discounted and rescaled.
theorem online_prior (d r old prior scale batch : Int) :
    (d-r)*(prior+old) + r*(prior+scale*batch) - d*prior =
      (d-r)*old + r*scale*batch := by
  grind

end TopicModels

namespace Discriminant

-- Each term is (observation, mean₀, mean₁) in whitened coordinates.
-- The common squared term cancels, so the difference of Gaussian
-- squared distances is affine when the classes share a covariance.
theorem shared_covariance (coordinates : List (Int × Int × Int)) :
    (coordinates.map (fun (x,a,_) => (x-a)^2)).sum -
      (coordinates.map (fun (x,_,b) => (x-b)^2)).sum =
    (coordinates.map (fun (x,a,b) => 2*x*(b-a) + a^2 - b^2)).sum := by
  induction coordinates with
  | nil => simp
  | cons p tail ih =>
    rcases p with ⟨x,a,b⟩
    simp only [List.map_cons, List.sum_cons]
    grind

-- The QDA lab uses covariances with opposite off-diagonals ±b.
-- After clearing the common determinant, the cross term alone survives.
def quadratic (a b c x z : Int) := c*x*x - 2*b*x*z + a*z*z

theorem opposite_slopes (a b c x z : Int) :
    quadratic a (-b) c x z - quadratic a b c x z = 4*b*x*z := by
  unfold quadratic
  grind

end Discriminant
