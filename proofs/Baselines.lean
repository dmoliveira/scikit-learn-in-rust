import Std

namespace Baselines

-- Two names share a column. Using the same relative sign in both rows,
-- the mean of the two possible hashed dot products is the original dot
-- product. This is an average over signs, not a promise for one hash.
theorem signed_bucket_average (x y u v : Int) :
    (x+y)*(u+v) + (x-y)*(u-v) = 2*(x*u+y*v) ∧
    (x-y)*(u-v) - (x*u+y*v) = -(x*v+y*u) := by
  constructor <;> grind

-- Each token contributes +1 or -1. Testing the reduced value instead
-- of the stored coordinate loses exactly the nonempty balanced buckets.
theorem binary_bucket_cancellation (pos neg : Nat) :
    let occupied := if pos + neg = 0 then 0 else 1
    let nonzero := if (pos : Int) - neg = 0 then 0 else 1
    nonzero ≤ occupied ∧
      (nonzero ≠ occupied ↔ pos = neg ∧ 0 < pos) := by
  dsimp only
  split <;> split <;> omega

-- One count per document comes from the first occurrence. All other
-- occurrences are repeats. Blank documents contribute zero to both sums.
theorem term_frequency_split (rows : List Nat) :
    rows.sum = (rows.map (fun n => if n = 0 then 0 else 1)).sum +
      (rows.map (fun n => n - 1)).sum := by
  induction rows with
  | nil => rfl
  | cons n ns ih =>
    simp only [List.map_cons, List.sum_cons]
    split <;> omega

-- Suppose b occurs in more documents. With one slot and no tie,
-- a wins by raw count exactly when its extra repeats erase that lead.
theorem binary_budget_flip (a b : List Nat) :
    let hits := fun (xs : List Nat) => (xs.map (fun n => if n = 0 then 0 else 1)).sum
    let repeats := fun (xs : List Nat) => (xs.map (fun n => n - 1)).sum
    hits a < hits b →
      (b.sum < a.sum ↔ hits b - hits a + repeats b < repeats a) := by
  have ha := term_frequency_split a
  have hb := term_frequency_split b
  dsimp only
  omega

-- A block of query rows writes exactly where the same rows would land
-- in one dense matrix. Even a row with no hits advances the row count.
theorem query_block_offset (before rows row col width : Nat)
    (hr : row < rows) (hc : col < width) :
    let start := before * width
    let target := start + (row * width + col)
    target = (before + row) * width + col ∧
      start ≤ target ∧ target < start + rows * width := by
  have bound := Nat.mul_le_mul_right width (Nat.succ_le_of_lt hr)
  rw [Nat.succ_mul] at bound
  dsimp only
  rw [Nat.add_mul]
  omega

-- A patch row packs all channels of one pixel before moving to the
-- next column. Quotients and remainders recover the three coordinates.
theorem patch_channel_roundtrip (row col channel width channels : Nat)
    (hx : col < width) (hc : channel < channels) :
    let offset := (row * width + col) * channels + channel
    offset / channels / width = row ∧
      offset / channels % width = col ∧ offset % channels = channel := by
  have unpack (outer inner stride : Nat) (h : inner < stride) :
      (outer * stride + inner) / stride = outer ∧
      (outer * stride + inner) % stride = inner := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt h,
        Nat.zero_add, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h]
    exact ⟨rfl, rfl⟩
  dsimp only
  obtain ⟨pixels, color⟩ := unpack (row * width + col) channel channels hc
  rw [pixels]
  exact ⟨(unpack row col width hx).1, (unpack row col width hx).2, color⟩

-- Encoding consults the training vocabulary, not the numeric value.
-- Looking up names again recovers precisely the known entries, including
-- an explicit zero (or any other value), in the original record order.
theorem dictionary_known_entries {Key Value : Type} (row : List (Key × Value))
    (index : Key → Option Nat) (name : Nat → Key)
    (trained : ∀ k j, index k = some j → name j = k) :
    let packed := row.filterMap (fun e => (index e.1).map (fun j => (j, e.2)))
    packed.map (fun e => (name e.1, e.2)) =
      row.filter (fun e => (index e.1).isSome) := by
  dsimp only
  induction row with
  | nil => rfl
  | cons e rest ih =>
    cases h : index e.1 with
    | none => simp [h, ih]
    | some j => simp [h, trained e.1 j h, ih]

-- A compact vocabulary can use a different internal order. Following
-- the selected positions recovers exactly the nonzero readings, in
-- requested order, provided each retained slot still names the same key.
theorem dictionary_selected_nonzero {Key : Type} (chosen : List Nat)
    (slot : Nat → Nat) (old small : Nat → Key × Int)
    (aligned : ∀ j ∈ chosen, small (slot j) = old j) :
    ((chosen.map slot).map small).filter (fun p => p.2 != 0) =
      (chosen.filter (fun j => (old j).2 != 0)).map old := by
  induction chosen with
  | nil => rfl
  | cons j js ih =>
    have head := aligned j (by simp)
    have tail := ih (fun k hk => aligned k (List.mem_cons_of_mem j hk))
    simp only [List.map_cons, head, List.filter_cons]
    split <;> simp only [List.map_cons, tail]

-- A numeric key and a tag can land in one unsigned column. Provided
-- the contributions are already integers, wrapping after each addition
-- gives exactly the same residue as wrapping the final sum.
theorem dictionary_unsigned_sum (readings : List Nat) (start modulus : Nat) :
    readings.foldl (fun a b => (a + b) % modulus) (start % modulus) =
      (start + readings.sum) % modulus := by
  induction readings generalizing start with
  | nil => simp
  | cons x xs ih =>
    rw [List.foldl_cons, Nat.mod_add_mod, ih, List.sum_cons, Nat.add_assoc]

-- Two equal-width vocabularies can swap the columns of a fitted linear
-- predictor. The score changes exactly when both counts and weights differ.
theorem swapped_word_gap (x y a b : Int) :
    (a*x + b*y) - (a*y + b*x) = (a-b)*(x-y) ∧
    (a*x + b*y = a*y + b*x ↔ a = b ∨ x = y) := by
  have gap : (a*x + b*y) - (a*y + b*x) = (a-b)*(x-y) := by grind
  refine ⟨gap, ?_⟩
  have zero := Int.mul_eq_zero (a := a-b) (b := x-y)
  omega

-- Select names and readings using the same fitted positions. Even if two
-- labels coincide, zipping the outputs recovers the original column pairs.
theorem selected_column_pairs {Label Value : Type} (positions : List Nat)
    (name : Nat → Label) (reading : Nat → Value) :
    (positions.map name).zip (positions.map reading) =
      positions.map (fun j => (name j, reading j)) := by
  induction positions with
  | nil => rfl
  | cons j rest ih => simp [ih]

-- The one-based nearest rank for a nonempty P95 sample covers at least
-- 19/20 of the data, and a rank one smaller would miss that threshold.
theorem p95_rank (n : Nat) (positive : n > 0) :
    19 * n ≤ 20 * (n - n / 20) ∧ 20 * (n - n / 20 - 1) < 19 * n := by
  omega

-- Work in half-rank steps so the midpoint of an even-sized tie is exact.
-- It uniquely minimizes the worst distance to the two extreme ranks.
theorem tied_rank_center (lo hi candidate : Int) (sorted : lo ≤ hi) :
    2*lo ≤ lo + hi ∧ lo + hi ≤ 2*hi ∧
    max (candidate - 2*lo) (2*hi - candidate) =
      (hi - lo) + max (candidate - (lo + hi)) ((lo + hi) - candidate) ∧
    (max (candidate - 2*lo) (2*hi - candidate) ≤ hi - lo ↔ candidate = lo + hi) := by
  omega

-- MovieLens: only the two bias columns are nonzero. Scoring a residual
-- target instead of restoring the global training mean gives the same
-- signed error, hence the same absolute and squared errors.
theorem rating_residual (stars mean user movie : Int) :
    (stars - mean) - (user + movie) = stars - (mean + user + movie) := by
  omega

-- One column of training pairs (x, z) in standardized target units.
-- The intercept has no penalty; set alpha to zero for ordinary least squares.
def lineCost (rows : List (Int × Int)) (w b alpha : Int) : Int :=
  (rows.map (fun r => (r.2 - (w*r.1 + b))^2)).sum + alpha*w^2

-- Restoring y = m + s*z changes the slope and intercept, but multiplies
-- every candidate's objective by the same s². A comparison of predictions
-- after decoding can therefore miss a mistake in the fitted target units.
theorem target_line_units (rows : List (Int × Int)) (m s w b alpha : Int) :
    lineCost (rows.map (fun r => (r.1, m + s*r.2))) (s*w) (m + s*b) alpha =
      s^2 * lineCost rows w b alpha := by
  induction rows with
  | nil => simp [lineCost]; grind
  | cons r rs ih =>
    simp only [lineCost, List.map_cons, List.sum_cons] at *
    grind

-- The two binary probability columns are (unit-p, p) in integer units.
-- With a free intercept the slope is b-a. Twice the sum of squared
-- coefficients exceeds the squared slope by exactly (a+b)^2.
theorem binary_stack_penalty (a b c p unit : Int) :
    c*unit + a*(unit-p) + b*p = (c+a)*unit + (b-a)*p ∧
    2*(a*a + b*b) = (b-a)*(b-a) + (a+b)*(a+b) := by
  constructor <;> grind

-- Mirroring centered readings preserves their second and fourth moments.
-- Move the mean by d. The new fourth sums differ by a third-moment term;
-- the newly added rows contribute the same amount on both sides.
theorem mirrored_fourth_gap (xs : List Int) (d : Int) (centered : xs.sum = 0) :
    (xs.map (fun x => (-x - d)^4)).sum - (xs.map (fun x => (x - d)^4)).sum =
      8*d*(xs.map (fun x => x^3)).sum := by
  have translate (ys : List Int) :
      (ys.map (fun x => (-x - d)^4)).sum - (ys.map (fun x => (x - d)^4)).sum =
        8*d*((ys.map (fun x => x^3)).sum + d^2 * ys.sum) := by
    induction ys with
    | nil => simp
    | cons y rest ih =>
      simp only [List.map_cons, List.sum_cons]
      grind
  simp only [translate, centered, Int.mul_zero, Int.add_zero]

-- Completing the square for a constant predictor: n times its squared error
-- exceeds the optimum by (n*c - total)^2. No division or integral mean needed.
theorem mean_excess (n total squares c : Int) :
    n * (squares - 2*c*total + n*c*c) - (n*squares - total*total) =
      (n*c-total)*(n*c-total) := by
  grind

-- A CART split with positive child masses a and b removes the same
-- nonnegative term from squared loss (l,r are target sums) and each
-- Gini contribution (l,r are class masses). Clear the factor a*b*(a+b).
def splitGain (a b l r : Int) : Int :=
  (a+b)*(b*l*l + a*r*r) - a*b*(l+r)*(l+r)

theorem split_gain_square (a b l r : Int) :
    splitGain a b l r = (b*l-a*r)*(b*l-a*r) := by
  unfold splitGain
  grind

-- Two cuts can agree on the training groups but swap their children.
-- A query sent left by both then sees l/a vs r/b. For positive masses,
-- clearing denominators shows when these two predictions disagree.
theorem split_gain_swap (a b l r : Int) :
    splitGain b a r l = splitGain a b l r ∧
    (splitGain a b l r ≠ 0 ↔ b*l ≠ a*r) := by
  rw [split_gain_square, split_gain_square]
  constructor
  · grind
  · simp [Int.mul_eq_zero, Int.sub_eq_zero]

private theorem square_nonneg (v : Int) : 0 ≤ v*v := by
  by_cases h : 0 ≤ v
  · exact Int.mul_nonneg h h
  · have neg : 0 ≤ -v := by omega
    have := Int.mul_nonneg neg neg
    grind

theorem split_gain_nonneg (a b l r : Int) : 0 ≤ splitGain a b l r := by
  rw [split_gain_square]
  exact square_nonneg _

theorem gini_gain_nonneg (a b : Int) (bins : List (Int × Int)) :
    0 ≤ (bins.map (fun p => splitGain a b p.1 p.2)).sum := by
  induction bins with
  | nil => simp
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Int.add_nonneg (split_gain_nonneg _ _ _ _) ih

private theorem reversed_mass (ws : List Int) :
    (ws.map (fun w => -w)).sum = -ws.sum := by
  induction ws with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; omega

-- For a bootstrap draw u/d and positive total mass, a prefix passes the
-- draw when u * total < d * prefix. Reversing all signs flips the
-- denominator inequality and leaves every boundary (including ties) intact.
theorem bootstrap_prefix (ws : List Int) (k : Nat) (u d : Int) :
    let neg := ws.map (fun w => -w)
    u * ws.sum < d * (ws.take k).sum ↔ u * neg.sum > d * (neg.take k).sum := by
  have take_neg : (ws.map (fun w => -w)).take k = (ws.take k).map (fun w => -w) := by
    induction ws generalizing k with
    | nil => simp
    | cons w ws ih =>
      cases k with
      | zero => rfl
      | succ k => exact congrArg (List.cons (-w)) (ih k)
  simp only [take_neg, reversed_mass, Int.mul_neg]
  omega

-- Adding a tree increases n·Σe² − (Σe)² by the sum of squared
-- differences between its error and those of the earlier trees.
private theorem disagreement (x : Int) (es : List Int) :
    0 ≤ (es.length : Int)*x*x - 2*x*es.sum + (es.map (fun e => e*e)).sum := by
  induction es with
  | nil => simp
  | cons y ys ih =>
    have := square_nonneg (x-y)
    simp only [List.length_cons, Int.natCast_add, Int.natCast_one, List.sum_cons, List.map_cons]
    grind

-- The forest's squared error is at most the mean of the individual
-- squared errors, pointwise. Multiply through by n² to avoid division.
theorem forest_mean_bound (errors : List Int) :
    errors.sum*errors.sum ≤ (errors.length : Int)*(errors.map (fun e => e*e)).sum := by
  induction errors with
  | nil => simp
  | cons x xs ih =>
    have := disagreement x xs
    simp only [List.length_cons, Int.natCast_add, Int.natCast_one, List.sum_cons, List.map_cons]
    grind

-- One least-squares boosting leaf. n is total weight, s and q are the
-- weighted sums of residuals and squared residuals. Subtracting p/d times
-- the leaf mean from each residual cannot increase training SSE for
-- 0 ≤ p/d ≤ 2. Multiply every residual by n*d to clear denominators.
def leafLoss (n s q scale shift : Int) :=
  scale*scale*q - 2*scale*shift*s + n*shift*shift

theorem residual_shrinkage (n s q p d : Int) (hn : 0 < n)
    (lo : 0 ≤ p) (hi : p ≤ 2*d) :
    leafLoss n s q (n*d) (p*s) ≤ leafLoss n s q (n*d) 0 := by
  have gain : leafLoss n s q (n*d) 0 - leafLoss n s q (n*d) (p*s) =
      n*(p*(2*d-p))*(s*s) := by
    unfold leafLoss
    grind
  have pos : 0 ≤ n*(p*(2*d-p))*(s*s) :=
    Int.mul_nonneg (Int.mul_nonneg (by omega) (Int.mul_nonneg lo (by omega))) (square_nonneg s)
  omega

-- Histogram Newton leaf: G and H are gradient and Hessian sums, λ is
-- the L2 penalty. For D = H + λ > 0 the quadratic 2Gv + Dv² is minimized
-- by v = -G/D with value -G²/D (the negative split score). Clear D and
-- the squared denominator of any competing rational step p/q.
theorem histogram_newton_bound (g h penalty p q : Int) :
    -(g*g)*q*q ≤ (h+penalty)*(2*g*p*q + (h+penalty)*p*p) := by
  have := square_nonneg (g*q + (h+penalty)*p)
  grind

-- For negative regularized curvature the quadratic instead decreases
-- without bound along one ray, regardless of its linear term.
theorem signed_leaf_ray (g h penalty t : Int) (hd : h + penalty < 0) (ht : 0 ≤ t) :
    let v := if 0 ≤ g then -t else t
    2*g*v + (h+penalty)*v*v ≤ -(t*t) := by
  have bound := Int.mul_nonpos_of_nonpos_of_nonneg
    (show h + penalty + 1 ≤ 0 by omega) (square_nonneg t)
  dsimp only
  split
  · have := Int.mul_nonneg (show 0 ≤ g by omega) ht
    grind
  · have := Int.mul_nonpos_of_nonpos_of_nonneg (show g ≤ 0 by omega) ht
    grind

-- For positive regularized child Hessians a,b the parent denominator
-- is a+b-λ, not a+b. Clearing all three denominators in the split gain
-- exposes the penalty that can make a proposed split unprofitable.
theorem histogram_split_gain (a b l r penalty : Int) :
    (a+b-penalty)*(b*l*l + a*r*r) - a*b*(l+r)*(l+r) =
      (b*l-a*r)*(b*l-a*r) - penalty*(b*l*l + a*r*r) := by
  grind

-- A row may count for leaf eligibility without changing any weighted
-- sum. Apply this equality separately to gradients and curvatures.
theorem histogram_masked_rows (rows : List (Int × Int)) :
    (rows.map (fun p => p.1 * p.2)).sum =
      ((rows.filter (fun p => p.1 != 0)).map (fun p => p.1 * p.2)).sum ∧
    rows.length = (rows.filter (fun p => p.1 != 0)).length +
      (rows.filter (fun p => p.1 == 0)).length := by
  induction rows with
  | nil => simp
  | cons p rows ih =>
    by_cases h : p.1 = 0 <;> simp [h, ih.1, ih.2] <;> omega

-- For a positive rank numerator r = n*j and b bins, the first
-- zero-based index whose cumulative count reaches r/b is (r-1)/b.
-- Equality on the right is the case that averages adjacent values.
theorem histogram_cut_rank (r b : Nat) (hr : 0 < r) (hb : 0 < b) :
    b * ((r-1) / b) < r ∧ r ≤ b * (((r-1) / b) + 1) := by
  have := Nat.mod_add_div (r-1) b
  have := Nat.mod_lt (r-1) hb
  rw [Nat.mul_add, Nat.mul_one]
  omega

-- In Floyd's sampler, earlier columns are strictly below the current
-- endpoint. On a repeated draw the endpoint is therefore a fresh column.
-- Either branch adds exactly one candidate and restores the next bound.
theorem histogram_floyd_step (chosen : List Nat) (last draw : Nat)
    (unique : chosen.Nodup) (below : ∀ j ∈ chosen, j < last) (valid : draw ≤ last) :
    let added := if draw ∈ chosen then last else draw
    let next := added :: chosen
    next.Nodup ∧ next.length = chosen.length + 1 ∧ (∀ j ∈ next, j < last + 1) := by
  have fresh : last ∉ chosen := fun member => Nat.lt_irrefl _ (below last member)
  dsimp only
  refine ⟨List.nodup_cons.mpr ⟨?_, unique⟩, rfl, ?_⟩
  · split <;> assumption
  · intro j member
    rcases List.mem_cons.mp member with rfl | old
    · split <;> omega
    · exact Nat.lt_succ_of_lt (below j old)

-- A split mask records the outcome of the comparison for 64 queries,
-- including the learned direction for missing features. Compare following
-- one path with propagating all active rows down both branches.
inductive MaskTree where
  | leaf (id : Nat)
  | split (mask : BitVec 64) (left right : MaskTree)

-- A saved tree numbers every node in preorder. Its left child follows
-- immediately; the right child skips exactly the entire left subtree.
def MaskTree.nodes : MaskTree → Nat
  | .leaf _ => 1
  | .split _ l r => l.nodes + r.nodes + 1

def MaskTree.preorder (start : Nat) : MaskTree → List Nat
  | .leaf _ => [start]
  | .split _ l r =>
      start :: (l.preorder (start + 1) ++ r.preorder (start + 1 + l.nodes))

-- Every subtree consumes one contiguous range, with no aliases or gaps.
theorem preorder_span (t : MaskTree) (start : Nat) :
    t.preorder start = List.range' start t.nodes := by
  induction t generalizing start with
  | leaf => rfl
  | split mask l r hl hr =>
    rw [MaskTree.preorder, hl, hr, List.range'_append_1, MaskTree.nodes, List.range'_succ]

-- An embedding packs only leaves into columns, but names each column by
-- its original node. Turning right skips all nodes for the name and only
-- the leaves of the left subtree for the column.
def MaskTree.leafNodes (start : Nat) : MaskTree → List Nat
  | .leaf _ => [start]
  | .split _ l r => l.leafNodes (start + 1) ++ r.leafNodes (start + 1 + l.nodes)

def MaskTree.reached (row start : Nat) : MaskTree → Nat × Nat
  | .leaf _ => (0, start)
  | .split mask l r =>
      if mask.getLsbD row then l.reached row (start + 1)
      else
        let (column, node) := r.reached row (start + 1 + l.nodes)
        ((l.leafNodes (start + 1)).length + column, node)

theorem leaf_column_node (t : MaskTree) (row start : Nat) :
    let hit := t.reached row start
    hit.1 < (t.leafNodes start).length ∧ (t.leafNodes start)[hit.1]? = some hit.2 := by
  induction t generalizing start with
  | leaf => simp [MaskTree.reached, MaskTree.leafNodes]
  | split mask l r hl hr =>
    obtain ⟨bl, el⟩ := hl (start + 1)
    obtain ⟨br, er⟩ := hr (start + 1 + l.nodes)
    simp only [MaskTree.reached, MaskTree.leafNodes, List.length_append]
    split
    · exact ⟨by omega, (List.getElem?_append_left bl).trans el⟩
    · refine ⟨by omega, ?_⟩
      rw [List.getElem?_append_right (by omega), Nat.add_sub_cancel_left, er]

def MaskTree.walk (row : Nat) : MaskTree → Nat
  | .leaf id => id
  | .split mask l r => if mask.getLsbD row then l.walk row else r.walk row

def MaskTree.visits (row : Nat) (active : BitVec 64) : MaskTree → List Nat
  | .leaf id => if active.getLsbD row then [id] else []
  | .split mask l r =>
      l.visits row (active &&& mask) ++ r.visits row (active &&& ~~~mask)

theorem histogram_mask_walk (t : MaskTree) (active : BitVec 64) (row : Nat) (h : row < 64) :
    t.visits row active = if active.getLsbD row then [t.walk row] else [] := by
  induction t generalizing active with
  | leaf => rfl
  | split mask l r hl hr =>
    simp only [MaskTree.visits, MaskTree.walk, hl, hr, BitVec.getLsbD_and, BitVec.getLsbD_not]
    cases active.getLsbD row <;> cases mask.getLsbD row <;> simp [h]

-- A pair of rows has one active column per tree, in disjoint blocks.
-- Reading the second row at the first row's active indices counts
-- exactly the trees in which they share a leaf.
theorem shared_leaf_count (leaves : List (Nat × Nat)) :
    (leaves.map (fun p => if p.1 = p.2 then 1 else 0)).sum =
      leaves.countP (fun p => decide (p.1 = p.2)) := by
  induction leaves with
  | nil => simp
  | cons p ps ih =>
    by_cases h : p.1 = p.2 <;> simp [h, ih, Nat.add_comm]

-- Pair the smallest target with the largest, and so on. Any median m
-- lies in every resulting interval, including for an even number of rows.
def pairCost (p : Int × Int) (c : Int) : Nat :=
  (p.1 - c).natAbs + (p.2 - c).natAbs

theorem median_minimizes_pairs (pairs : List (Int × Int)) (m c : Int)
    (straddle : ∀ p ∈ pairs, p.1 ≤ m ∧ m ≤ p.2) :
    (pairs.map (pairCost · m)).sum ≤ (pairs.map (pairCost · c)).sum := by
  induction pairs with
  | nil => simp
  | cons p rest ih =>
    have bounds := straddle p (by simp)
    have head : pairCost p m ≤ pairCost p c := by
      unfold pairCost
      omega
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add head (ih (fun q h => straddle q (List.mem_cons_of_mem _ h)))

-- With odd sample count, the unpaired middle observation is the median.
theorem median_minimizes_odd (pairs : List (Int × Int)) (m c : Int)
    (straddle : ∀ p ∈ pairs, p.1 ≤ m ∧ m ≤ p.2) :
    (pairs.map (pairCost · m)).sum ≤ (pairs.map (pairCost · c)).sum + (m-c).natAbs := by
  have := median_minimizes_pairs pairs m c straddle
  omega

-- ANOVA: each class contributes its within-class sum of squares plus
-- n times the squared distance between its mean and the global mean.
-- Variables can be scaled by a common denominator to represent rational means.
theorem anova_group (n total squares groupMean globalMean : Int)
    (center : total = n*groupMean) :
    leafLoss n total squares 1 globalMean =
    leafLoss n total squares 1 groupMean + n*(groupMean-globalMean)^2 := by
  unfold leafLoss
  grind

-- For a sparse feature, the cross moment about the full target mean
-- equals the stored-row cross moment plus a mean-shift correction.
theorem sparse_cross (xy xSum count localX localY fullY : Int)
    (mean : xSum = count*localX) :
    xy - xSum*fullY = xy - xSum*localY + count*localX*(localY-fullY) := by
  grind

-- One coordinate of a linear kernel, multiplied by n² to clear the
-- training mean's denominator. The new query q is not part of total.
theorem centered_cross_kernel (n total q x : Int) :
    n^2*(q*x) - n*(total*x) - n*(q*total) + total^2 =
      (n*q-total)*(n*x-total) := by
  grind

-- PAVA replaces a downward step by the pooled value c. The residuals
-- balance at c: a*(l-c) = b*(c-r) = t. No feasible u ≤ v improves it.
theorem pool_violation (a b l r c t u v : Int)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (ht : 0 ≤ t)
    (left : a*(l-c) = t) (right : b*(c-r) = t) (ordered : u ≤ v) :
    a*(l-c)^2 + b*(r-c)^2 ≤ a*(l-u)^2 + b*(r-v)^2 := by
  have identity : a*(l-u)^2 + b*(r-v)^2 - (a*(l-c)^2 + b*(r-c)^2) =
      a*((u-c)*(u-c)) + b*((v-c)*(v-c)) + 2*t*(v-u) := by
    have := congrArg (fun x => x*(u-c)) left
    have := congrArg (fun x => x*(v-c)) right
    grind
  have := Int.mul_nonneg ha (square_nonneg (u-c))
  have := Int.mul_nonneg hb (square_nonneg (v-c))
  have := Int.mul_nonneg (show 0 ≤ 2*t by omega) (show 0 ≤ v-u by omega)
  omega

-- With valid physical bounds, clipping a missing-value prediction cannot
-- increase squared error against any possible true value in the interval.
theorem imputation_bounds (lo hi y pred : Int) (hl : lo ≤ y) (hh : y ≤ hi) :
    (max lo (min hi pred) - y)^2 ≤ (pred - y)^2 := by
  by_cases below : pred < lo
  · rw [Int.min_eq_right (by omega : pred ≤ hi), Int.max_eq_left (by omega : pred ≤ lo)]
    have := Int.mul_nonneg (show 0 ≤ lo-pred by omega) (show 0 ≤ 2*y-lo-pred by omega)
    grind
  by_cases above : hi < pred
  · rw [Int.min_eq_left (by omega : hi ≤ pred), Int.max_eq_right (by omega : lo ≤ hi)]
    have := Int.mul_nonneg (show 0 ≤ pred-hi by omega) (show 0 ≤ pred+hi-2*y by omega)
    grind
  rw [Int.min_eq_right (by omega : pred ≤ hi), Int.max_eq_right (by omega : lo ≤ pred)]
  exact Int.le_refl _

-- Adjusted Rand index for two partitions on the same observations.
-- For each unordered pair, count whether it is grouped in both partitions
-- (joint), only the first (left), or only the second (right).
-- Multiply numerator and denominator by 2 * total to clear the expected
-- agreement and the mean. Their difference counts discordant pairs.
def randNumerator (total joint left right : Int) :=
  2 * (total*joint - (joint+left)*(joint+right))

def randDenominator (total joint left right : Int) :=
  total * ((joint+left) + (joint+right)) - 2*(joint+left)*(joint+right)

theorem rand_gap (total joint left right : Int) :
    randDenominator total joint left right - randNumerator total joint left right =
    total * (left+right) := by
  unfold randDenominator randNumerator
  grind

-- For a nonzero denominator, ARI = 1 exactly when the two partitions
-- agree on every pair, regardless of the names assigned to the clusters.
theorem rand_perfect (total joint left right : Int) (ht : 0 < total)
    (hl : 0 ≤ left) (hr : 0 ≤ right) :
    randDenominator total joint left right = randNumerator total joint left right ↔
    left = 0 ∧ right = 0 := by
  have gap := rand_gap total joint left right
  constructor
  · intro equal
    by_cases same : left + right = 0
    · omega
    have := Int.mul_pos ht (show 0 < left + right by omega)
    omega
  · rintro ⟨rfl, rfl⟩
    simp at gap
    omega

-- Given a training mode, no other constant label makes fewer *training*
-- mistakes. There is no assumption about which class dominates future rows.
theorem majority_errors (ys : List Nat) (mode other : Nat)
    (most : ∀ k, ys.count k ≤ ys.count mode) :
    ys.countP (fun y => decide (y ≠ mode)) ≤ ys.countP (fun y => decide (y ≠ other)) := by
  have complement (k : Nat) (rows : List Nat) :
      rows.countP (fun y => decide (y ≠ k)) + rows.count k = rows.length := by
    induction rows with
    | nil => simp
    | cons y rest ih =>
      by_cases same : y = k <;> simp [same] at ih ⊢ <;> omega
  have := most other
  have hm := complement mode ys
  have ho := complement other ys
  omega

-- Decode an indicator row by reading active columns in declared order.
-- Repeated observations activate one column. Absent labels disappear.
def multilabelRow {α : Type} [DecidableEq α] (classes row : List α) : List α :=
  classes.filter fun key => decide (key ∈ row)

-- Can we change column order after discarding the original observations?
-- This works for every row exactly when the old vocabulary covers the new
-- one. A single label missing from the old vocabulary witnesses failure.
theorem multilabel_reencode {α : Type} [DecidableEq α] (old new : List α) :
    (∀ row, multilabelRow new (multilabelRow old row) = multilabelRow new row) ↔
      ∀ key ∈ new, key ∈ old := by
  constructor
  · intro agree key present
    have known : key ∈ multilabelRow new (multilabelRow old [key]) := by
      rw [agree]
      simp [multilabelRow, present]
    simp [multilabelRow] at known
    exact known.2
  · intro covers row
    induction new with
    | nil => rfl
    | cons head rest ih =>
      have first : head ∈ old := covers head (by simp)
      have tail := ih (fun k hk => covers k (by simp [hk]))
      simp [multilabelRow] at tail
      simp [multilabelRow, List.filter_cons, first, tail]

-- With ignored unknowns, none denotes a block with no active bit.
def oneHotLabel {α : Type} (keys : List α) (dropFirst : Bool) : Option Nat → Option α
  | none => if dropFirst then keys.head? else none
  | some j => keys[j + (if dropFirst then 1 else 0)]?

-- Dropping an extra first category or never learning it gives the same
-- active columns, but the same all-zero input decodes differently.
theorem one_hot_zero_gap {α : Type} (first : α) (rest : List α) :
    (∀ j, oneHotLabel (first :: rest) true (some j) = oneHotLabel rest false (some j)) ∧
    oneHotLabel (first :: rest) true none ≠ oneHotLabel rest false none := by
  simp [oneHotLabel]

-- A Python key outside both 64-bit ranges lies on the same side of
-- every compact integer. Comparing its sign is sufficient in this case.
theorem wide_category_order (wide compact : Int)
    (outside : wide < -(2^63) ∨ 2^64 ≤ wide)
    (inside : -(2^63) ≤ compact ∧ compact < 2^64) :
    (wide < compact ↔ wide < 0) ∧ (compact < wide ↔ 0 < wide) ∧ wide ≠ compact := by
  omega

-- Each ordinary ordinal code is a position. Which vocabulary changes
-- preserve the meaning of every previously valid code, even unused ones?
theorem declared_code_stability {α : Type} (old new : List α) :
    (∀ i, i < old.length → new[i]? = old[i]?) ↔ ∃ extra, new = old ++ extra := by
  constructor
  · induction old generalizing new with
    | nil => exact fun _ => ⟨new, rfl⟩
    | cons first rest ih =>
      intro same
      have zero := same 0 (by simp)
      cases new with
      | nil => simp at zero
      | cons head other =>
        have eq : head = first := by simpa using zero
        obtain ⟨extra, tail⟩ := ih other (by
          intro i hi
          simpa using same (i + 1) (by simpa using hi))
        exact ⟨extra, by simp [eq, tail]⟩
  · rintro ⟨extra, rfl⟩ i hi
    exact List.getElem?_append_left hi

-- Mark pooled positions true. A retained position counts its retained
-- predecessors. Every pooled position uses the total number retained.
def frequencyCode (mask : List Bool) (i : Nat) : Nat :=
  if mask[i]? = some true then mask.count false else (mask.take i).count false

-- For any fitted membership mask, two different ordinary positions
-- collide exactly when both belong to the pool. Neither an unknown nor
-- an ordinal missing token is an ordinary position in this statement.
theorem frequency_pool_collision (mask : List Bool) (i j : Nat)
    (before : i < j) (bound : j < mask.length) :
    frequencyCode mask i = frequencyCode mask j ↔
      mask[i]? = some true ∧ mask[j]? = some true := by
  have earlier : i < mask.length := by omega
  have step : (mask.take (i + 1)).count false ≤ (mask.take j).count false := by
    have sub := (List.take_sublist (i + 1) (mask.take j)).count_le false
    rwa [List.take_take, Nat.min_eq_left before] at sub
  have total := (List.take_sublist (j + 1) mask).count_le false
  rw [List.take_succ_eq_append_getElem earlier, List.count_append] at step
  rw [List.take_succ_eq_append_getElem bound, List.count_append] at total
  cases hi : mask[i] <;> cases hj : mask[j] <;>
    simp [frequencyCode, List.getElem?_eq_getElem earlier, List.getElem?_eq_getElem bound,
      hi, hj] at step total ⊢ <;> omega

-- In a column with n ordinary levels and a learned NaN at index n,
-- restore the missing index before checking for an unknown. The input
-- uses none for the NaN token; the output uses none for an unknown.
def ordinalIndex (n : Nat) (missing unknown code : Option Int) : Option Int :=
  let idx := if code = missing then some (n : Int) else code
  if idx = unknown then none else idx

-- Reserving codes outside 0..n-1 protects every ordinary index. For the
-- two exceptional events to *both* round-trip, the unknown token must
-- also differ from the restored index n, not just from the missing code.
theorem ordinal_roundtrip (n : Nat) (missing unknown : Option Int)
    (reserved : ∀ k : Nat, k < n → some (k : Int) ≠ missing ∧ some (k : Int) ≠ unknown) :
    (∀ k : Nat, k < n → ordinalIndex n missing unknown (some k) = some k) ∧
    ((ordinalIndex n missing unknown missing = some n ∧
      ordinalIndex n missing unknown unknown = none) ↔
      unknown ≠ missing ∧ some (n : Int) ≠ unknown) := by
  constructor
  · intro k hk
    obtain ⟨hm, hu⟩ := reserved k hk
    simp [ordinalIndex, hm, hu]
  · by_cases clash : some (n : Int) = unknown
    · subst unknown
      simp [ordinalIndex]
    · by_cases shared : unknown = missing <;> simp [ordinalIndex, shared, clash] at *

-- A pairwise vote lead survives even the worst confidence corrections.
-- Clear denominators in b + y/(3*dy) < a + x/(3*dx). For margin x/u
-- with positive unit u, dx = |x| + u; likewise for y. The weaker inclusive
-- bounds also cover corrections that reach either endpoint.
theorem pairwise_vote_lead (a b x y dx dy : Int) (lead : b < a)
    (px : 0 < dx) (py : 0 < dy) (lo : -dx ≤ x) (hi : y ≤ dy) :
    (3*b*dy + y)*dx < (3*a*dx + x)*dy := by
  have := Int.mul_pos (show 0 < 3*(a-b)-2 by omega) (Int.mul_pos px py)
  have lower := Int.mul_nonneg (show 0 ≤ x+dx by omega) (Int.le_of_lt py)
  have upper := Int.mul_nonneg (show 0 ≤ dy-y by omega) (Int.le_of_lt px)
  grind

-- Against words (+1,-1) and (-1,+1), distances distinguish two positive
-- scores even though their signs are identical. Use integer responses in
-- common units u to represent exact fractions x/u and y/u.
theorem output_code_margin (x y u : Int) (unit : 0 < u) (larger : x < y) :
    (x+u)^2 + (y-u)^2 < (x-u)^2 + (y+u)^2 := by
  have := Int.mul_pos unit (show 0 < y-x by omega)
  grind

-- A signed hard vote is a class code and an integer number of weight units.
-- A code with no votes scores zero, including gaps between observed codes.
def voteScore (votes : List (Nat × Int)) (code : Nat) :=
  (votes.map (fun (k, w) => if k = code then w else 0)).sum

theorem unvoted_score (votes : List (Nat × Int)) (code : Nat)
    (missing : code ∉ votes.map Prod.fst) : voteScore votes code = 0 := by
  induction votes with
  | nil => simp [voteScore]
  | cons pair tail ih =>
    rcases pair with ⟨k,w⟩
    simp only [List.map_cons, List.mem_cons, not_or] at missing
    simpa [voteScore, Ne.symm missing.1] using ih missing.2

-- If the best visited bin is positive, checking the visited bins suffices.
-- Otherwise the first zero wins, if one exists within this row's range.
-- If every eligible bin was visited, there are no missing bins to check.
theorem signed_vote_winner (votes : List (Nat × Int)) (best last : Nat)
    (visited : ∀ k ∈ votes.map Prod.fst, voteScore votes k ≤ voteScore votes best ∧
      (voteScore votes k = voteScore votes best → best ≤ k))
    (choice : 0 < voteScore votes best ∨
      (voteScore votes best = 0 ∧ ∀ j < best, voteScore votes j ≠ 0) ∨
      (∀ j ≤ last, j ∈ votes.map Prod.fst)) :
    ∀ k ≤ last, voteScore votes k ≤ voteScore votes best ∧
      (voteScore votes k = voteScore votes best → best ≤ k) := by
  intro k hk
  by_cases seen : k ∈ votes.map Prod.fst
  · exact visited k seen
  have zero := unvoted_score votes k seen
  rcases choice with positive | ⟨wins, first⟩ | full
  · omega
  · by_cases earlier : k < best
    · exact False.elim (first k earlier zero)
    · omega
  · exact False.elim (seen (full k hk))

-- Clear the denominator of a weighted average. Shifting every member by
-- the same amount shifts the prediction by that amount for any nonzero
-- total, including when some members have negative weights.
theorem voting_shift (members : List (Int × Int)) (shift : Int) :
    (members.map (fun (w, y) => w * (y + shift))).sum =
      (members.map (fun (w, y) => w * y)).sum + (members.map Prod.fst).sum * shift := by
  induction members with
  | nil => simp
  | cons pair tail ih =>
    rcases pair with ⟨w, y⟩
    simp only [List.map_cons, List.sum_cons, ih]
    grind

-- For one class the denominator of F1 is actual + predicted. The three
-- sufficient counts (actual, predicted and correct) add across batches.
def classCounts (rows : List (Nat × Nat)) (k : Nat) : Nat × Nat × Nat :=
  (rows.countP (fun r => r.1 == k), rows.countP (fun r => r.2 == k),
    rows.countP (fun r => r.1 == k && r.2 == k))

theorem class_counts_merge (a b : List (Nat × Nat)) (k : Nat) :
    classCounts (a ++ b) k =
      ((classCounts a k).1 + (classCounts b k).1,
       (classCounts a k).2.1 + (classCounts b k).2.1,
       (classCounts a k).2.2 + (classCounts b k).2.2) := by
  simp [classCounts, List.countP_append]

-- ROC AUC counts one win per positive/negative pair, half for a tie.
-- With scores reversed, the pairs below and above swap; ties stay tied.
-- Clearing halves, the two contributions sum to twice the number of pairs.
theorem auc_reverse_block (positives below tied above : Nat) :
    positives * (2 * below + tied) + positives * (2 * above + tied) =
      2 * positives * (below + tied + above) := by
  grind

-- Unshuffled KFold gives one extra row to each of the first n % k folds.
def foldStart (n k f : Nat) := f * (n / k) + min f (n % k)

theorem fold_boundaries (n k : Nat) (hk : 0 < k) :
    foldStart n k 0 = 0 ∧ foldStart n k k = n ∧
    ∀ f, foldStart n k (f + 1) =
      foldStart n k f + n / k + (if f < n % k then 1 else 0) := by
  refine ⟨by simp [foldStart], ?_, ?_⟩
  · unfold foldStart
    rw [Nat.min_eq_right (Nat.le_of_lt (Nat.mod_lt n hk)), Nat.add_comm]
    exact Nat.mod_add_div n k
  · intro f
    unfold foldStart
    rw [Nat.succ_mul]
    split <;> omega

-- Every row belongs to exactly one half-open validation interval.
theorem fold_block_cover (n k row : Nat) (hk : 0 < k) (hr : row < n) :
    ∃ f, f < k ∧ foldStart n k f ≤ row ∧ row < foldStart n k (f + 1) ∧
      ∀ g, foldStart n k g ≤ row → row < foldStart n k (g + 1) → g = f := by
  obtain ⟨first, last, _⟩ := fold_boundaries n k hk
  have mono : ∀ a b, a ≤ b → foldStart n k a ≤ foldStart n k b := by
    intro a b h
    exact Nat.add_le_add (Nat.mul_le_mul_right _ h) (by omega)
  have find (t : Nat) (h : row < foldStart n k t) :
      ∃ f, f < t ∧ foldStart n k f ≤ row ∧ row < foldStart n k (f + 1) := by
    induction t with
    | zero => omega
    | succ t ih =>
      by_cases before : row < foldStart n k t
      · obtain ⟨f, hf, lo, hi⟩ := ih before
        exact ⟨f, by omega, lo, hi⟩
      · exact ⟨t, by omega, by omega, h⟩
  obtain ⟨f, hf, lo, hi⟩ := find k (by omega)
  refine ⟨f, hf, lo, hi, ?_⟩
  intro g left right
  by_cases h : f < g
  · have := mono (f + 1) g h
    omega
  · by_cases h' : g < f
    · have := mono (g + 1) f h'
      omega
    · omega

-- The held-out row is absent from the two training slices. Indexing the
-- validation block at its local offset puts the prediction back at that row.
theorem fold_scatter (start stop n row : Nat)
    (lo : start ≤ row) (hi : row < stop) (bound : stop ≤ n) :
    let test := List.range' start (stop - start)
    let train := List.range start ++ List.range' stop (n - stop)
    row < n ∧ row ∉ train ∧ test[row - start]? = some row := by
  refine ⟨by omega, ?_, ?_⟩
  · simp [List.mem_range] <;> omega
  · rw [List.getElem?_range' (by omega)]
    simp [Nat.add_sub_of_le lo]

-- An ordinary fold needs exactly n indices while in use. Its training
-- offset i is unchanged in the prefix, then jumps by the held-out width.
theorem fold_training_offset (start stop n i : Nat)
    (ordered : start ≤ stop) (bound : stop ≤ n) (valid : i < n - (stop - start)) :
    let train := List.range start ++ List.range' stop (n - stop)
    train.length + (stop - start) = n ∧
      train[i]? = some (if i < start then i else i + (stop - start)) := by
  dsimp
  constructor
  · simp only [List.length_append, List.length_range, List.length_range']
    omega
  · split
    · rw [List.getElem?_append_left (by simp; omega), List.getElem?_range (by omega)]
    · rw [List.getElem?_append_right (by simp; omega), List.length_range,
          List.getElem?_range' (by omega), Nat.one_mul]
      congr 1
      omega

-- A fixed candidate sees just the two ordered lists. Changing a gap or
-- future row cannot change this fold's score. This says nothing about a
-- candidate grid derived from all observations, or the final full refit.
theorem fold_gap_invariance {α β γ : Type} (train test : List Nat)
    (before after : Nat → α) (fit : List α → β) (score : β → List α → γ)
    (same : ∀ i ∈ train ++ test, before i = after i) :
    score (fit (train.map before)) (test.map before) =
      score (fit (train.map after)) (test.map after) := by
  have tr : train.map before = train.map after := by
    apply List.map_congr_left
    exact fun i hi => same i (List.mem_append_left _ hi)
  have te : test.map before = test.map after := by
    apply List.map_congr_left
    exact fun i hi => same i (List.mem_append_right _ hi)
  rw [tr, te]

-- A start-aligned iterator can count complete windows first. Exactly the
-- emitted indices fit, so computing i * stride never overshoots the data.
theorem walk_forward_complete (rows train gap test stride i : Nat)
    (fits : train + gap + test ≤ rows) (step : 0 < stride) :
    i < (rows - (train + gap + test)) / stride + 1 ↔
      i * stride + train + gap + test ≤ rows := by
  rw [Nat.lt_succ_iff, Nat.le_div_iff_mul_le step, Nat.le_sub_iff_add_le fits]
  omega

-- One pair of scores per fold, in exact common units. Both candidates
-- have the same denominator, so the sign of this margin decides the winner.
-- This is an arithmetic specification, not a statement about f64 rounding.
theorem fold_order_margin (before after : List (Int × Int)) (h : before.Perm after) :
    (before.map Prod.fst).sum - (before.map Prod.snd).sum =
    (after.map Prod.fst).sum - (after.map Prod.snd).sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [List.map_cons, List.sum_cons]; omega
  | swap => simp only [List.map_cons, List.sum_cons]; omega
  | trans _ _ left right => exact left.trans right

-- The current training array is prefix ++ b ++ suffix, with a held out.
-- Swapping the equal-sized blocks restores a and holds out exactly b.
theorem fold_exchange {α : Type} (front a b back : List α)
    (same : a.length = b.length) :
    let train := front ++ (b ++ back)
    (train.take front.length ++ a ++ train.drop (front.length + a.length) =
      front ++ a ++ back) ∧
    (train.drop front.length).take a.length = b := by
  dsimp
  rw [same, ← List.drop_drop, List.take_left, List.drop_left,
      List.drop_left, List.take_left]
  exact ⟨rfl, rfl⟩

-- Stratified splits use one valid fold ID per row. Partitioning by that
-- ID puts a row in precisely one test set and all other training sets.
theorem fold_partition (n k row : Nat) (ids : Nat → Nat)
    (valid : ∀ i, i < n → ids i < k) (hr : row < n) :
    ids row < k ∧ ∀ f,
      let split := (List.range n).partition (fun i => ids i != f)
      (row ∈ split.1 ↔ ids row ≠ f) ∧ (row ∈ split.2 ↔ ids row = f) := by
  refine ⟨valid row hr, ?_⟩
  intro f
  simp [hr]

-- Capacity of fold f when n rows have been dealt round-robin from fold 0.
def foldQuota (n k f : Nat) := n / k + if f < n % k then 1 else 0

-- A class of size m starts where the previous n rows left off. Its first
-- m % k folds get an extra row, even if those folds wrap around zero.
-- The resulting total is exactly the ordinary KFold allocation.
theorem stratified_quota (n m k f : Nat) (hf : f < k) :
    foldQuota n k f + foldQuota m k ((f + k - n % k) % k) =
      foldQuota (n + m) k f := by
  have hk : 0 < k := by omega
  have hn := Nat.mod_lt n hk
  have hm := Nat.mod_lt m hk
  have wrap (x : Nat) (hx : x < k + k) :
      x % k = if x < k then x else x - k := by
    split
    · exact Nat.mod_eq_of_lt (by omega)
    · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
  unfold foldQuota
  rw [Nat.add_div hk, Nat.add_mod n m k,
      wrap (n % k + m % k) (by omega), wrap (f + k - n % k) (by omega)]
  grind

-- On the eight sign triples, opposite corners have the same squared
-- residual. Four representatives therefore suffice to compare models.
def cornerErrors (a b c : Int) :=
  (a+b+c)^2 + (a+b-c)^2 + (a-b+c)^2 + (a-b-c)^2

-- RFECV notebook, alpha = 1. Express the slopes in integer units and
-- multiply residuals by 25. Ridge shrinks A and B by 24/25; C's slope
-- on the training days has the opposite sign and a third of the size.
-- Relative to keeping A and B, skipping that width costs the smaller
-- of two penalties: dropping B or keeping the reversed C.
theorem rfecv_skipped_width (a b d : Int) :
    let one := cornerErrors a (25*b) (25*d)
    let two := cornerErrors a b (25*d)
    let three := cornerErrors a b (33*d)
    min one three - two = 4 * min (624 * b^2) (464 * d^2) := by
  dsimp [cornerErrors]
  have hb : cornerErrors a (25*b) (25*d) - cornerErrors a b (25*d) = 4 * (624 * b^2) := by
    unfold cornerErrors
    grind
  have hd : cornerErrors a b (33*d) - cornerErrors a b (25*d) = 4 * (464 * d^2) := by
    unfold cornerErrors
    grind
  unfold cornerErrors at hb hd
  omega

end Baselines
