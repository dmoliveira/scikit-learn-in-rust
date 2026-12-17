import TreeRouting

namespace PartitionPaths
open TreeRouting

-- The isolation depth cap is the bit width of sample size minus one.
def limit (n : Nat) := if n ≤ 1 then 0 else (n-1).log2 + 1

theorem least_depth {n : Nat} (positive : 0 < n) (k : Nat) :
    limit n ≤ k ↔ n ≤ 2^k := by
  unfold limit
  split
  · have : 0 < 2^k := Nat.pow_pos (by decide)
    omega
  · rw [Nat.succ_le_iff, Nat.log2_lt (by omega)]
    omega

-- The two replacement-draw formulas agree in exact arithmetic. The
-- second does not materialize a span between opposite extreme endpoints.
theorem weighted_cut (a b u : Rat) :
    a + u * (b - a) = a * (1 - u) + b * u := by grind

-- Assume the proposed threshold is at least the observed minimum.
-- A rounded upper endpoint can work only with actual right-going gaps.
theorem split_iff (xs : List (Option Int)) (lo hi cut : Int) (dir : Bool)
    (low : some lo ∈ xs) (high : some hi ∈ xs)
    (bound : ∀ v, some v ∈ xs → v ≤ hi) (start : lo ≤ cut) :
    let p := goesLeft (some cut) dir
    xs.filter p ≠ [] ∧ xs.filter (fun v => !p v) ≠ [] ↔
      cut < hi ∨ (none ∈ xs ∧ dir = false) := by
  intro p
  have left : xs.filter p ≠ [] :=
    fun empty => List.filter_eq_nil_iff.mp empty _ low (by simp [p, goesLeft, start])
  rw [and_iff_right left]
  constructor
  · intro right
    obtain ⟨v, hv⟩ := List.exists_mem_of_ne_nil _ right
    obtain ⟨mem, h⟩ := List.mem_filter.mp hv
    cases v with
    | none => exact Or.inr ⟨mem, by simpa [p, goesLeft] using h⟩
    | some x =>
      have := bound x mem
      simp [p, goesLeft] at h
      omega
  · rintro (h | ⟨mem, rfl⟩) empty
    · exact List.filter_eq_nil_iff.mp empty _ high (by simp [p, goesLeft, h])
    · exact List.filter_eq_nil_iff.mp empty _ mem rfl

-- The left cursor writes the next accepted row, the scratch vector
-- collects the rest. Neither side sorts or deduplicates sampled IDs.
def push (p : Nat → Bool) (buffers : List Nat × List Nat) (i : Nat) :=
  if p i then (buffers.1 ++ [i], buffers.2) else (buffers.1, buffers.2 ++ [i])

theorem stable_children (rows : List Nat) (p : Nat → Bool) (left right : List Nat) :
    rows.foldl (push p) (left, right) =
      (left ++ rows.filter p, right ++ rows.filter fun i => !p i) := by
  induction rows generalizing left right with
  | nil => simp
  | cons i rows ih => cases h : p i <;> simp [push, h, ih]

abbrev Shape := Tree Unit
abbrev Data := Nat → Row

def branch (x : Data) (c : Cut) (rows : List Nat) (side : Bool) :=
  rows.filter fun i => c.left (x i) == side

private theorem total (x : Data) (c : Cut) (rows : List Nat) :
    (branch x c rows true).length + (branch x c rows false).length = rows.length := by
  induction rows with
  | nil => rfl
  | cons i rows ih =>
    unfold branch at *
    cases h : c.left (x i) <;> simp [h] at ih ⊢ <;> omega

-- Reconstruct the increasing leaf node IDs for the column names.
def catalog (base : Nat) : Shape → List Nat
  | .leaf _ => [base]
  | .branch _ l r => catalog (base+1) l ++ catalog (base+1+l.nodes) r

theorem catalog_size (base : Nat) (t : Shape) : (catalog base t).length = t.leaves := by
  induction t generalizing base with
  | leaf => rfl
  | branch _ _ _ il ir => simp [catalog, Tree.leaves, il, ir]

private theorem inside {base node : Nat} {t : Shape} (h : node ∈ catalog base t) :
    base ≤ node ∧ node < base + t.nodes := by
  induction t generalizing base with
  | leaf => simp [catalog] at h; rw [Tree.nodes]; omega
  | branch _ _ _ il ir =>
    rw [catalog, List.mem_append] at h
    rw [Tree.nodes]
    rcases h with h | h
    · have := il h; omega
    · have := ir h; omega

theorem leaf_order (base : Nat) (t : Shape) : (catalog base t).Pairwise (· < ·) := by
  induction t generalizing base with
  | leaf => simp [catalog]
  | branch _ _ _ il ir =>
    rw [catalog, List.pairwise_append]
    refine ⟨il _, ir _, fun i hi j hj => ?_⟩
    exact Nat.lt_of_lt_of_le (inside hi).2 (inside hj).1

def rank (q : Row) : Shape → Nat
  | .leaf _ => 0
  | .branch c l r => if c.left q then rank q l else l.leaves + rank q r

theorem reached_column (q : Row) (base : Nat) (t : Shape) :
    rank q t < t.leaves ∧ (catalog base t)[rank q t]? = some (locate q base t).1 := by
  induction t generalizing base with
  | leaf => exact ⟨Nat.zero_lt_one, rfl⟩
  | branch c l r il ir =>
    obtain ⟨bl, hl⟩ := il (base+1)
    obtain ⟨br, hr⟩ := ir (base+1+l.nodes)
    simp only [rank, Tree.leaves, catalog, locate]
    cases c.left q
    · simp only [Bool.false_eq_true, ite_false]
      rw [List.getElem?_append_right (by rw [catalog_size]; omega), catalog_size,
        Nat.add_sub_cancel_left, hr]
      exact ⟨by omega, rfl⟩
    · simp only [ite_true]
      exact ⟨by omega, (List.getElem?_append_left (by rw [catalog_size]; exact bl)).trans hl⟩

-- A successful cut never leaves an empty child. Recursively check the
-- final slices; this includes a stump, repeated IDs and an unbalanced tree.
def occupied (x : Data) (rows : List Nat) : Shape → Prop
  | .leaf _ => 0 < rows.length
  | .branch c l r =>
    occupied x (branch x c rows true) l ∧ occupied x (branch x c rows false) r

theorem training_catalog (x : Data) {rows : List Nat} {t : Shape}
    (valid : occupied x rows t) (base node : Nat) :
    node ∈ catalog base t ↔ ∃ i ∈ rows, (locate (x i) base t).1 = node := by
  induction t generalizing rows base with
  | leaf =>
    obtain ⟨i, hi⟩ := List.exists_mem_of_ne_nil _ (List.length_pos_iff.mp valid)
    simp [catalog, locate, eq_comm, show ∃ i, i ∈ rows from ⟨i, hi⟩]
  | branch c l r il ir =>
    rw [occupied] at valid
    rw [catalog, List.mem_append, il valid.1, ir valid.2]
    simp only [branch, List.mem_filter, beq_iff_eq, locate]
    constructor
    · rintro (⟨i, ⟨mem, h⟩, eq⟩ | ⟨i, ⟨mem, h⟩, eq⟩) <;>
        exact ⟨i, mem, by simpa [h] using eq⟩
    · rintro ⟨i, mem, eq⟩
      cases h : c.left (x i) with
      | true => exact Or.inl ⟨i, ⟨mem, h⟩, by simpa [h] using eq⟩
      | false => exact Or.inr ⟨i, ⟨mem, h⟩, by simpa [h] using eq⟩

-- Path length uses the number of splits, not the preorder ID or rank.
def steps (q : Row) : Shape → Nat
  | .leaf _ => 0
  | .branch c l r => 1 + if c.left q then steps q l else steps q r

def slice (x : Data) (q : Row) (rows : List Nat) : Shape → List Nat
  | .leaf _ => rows
  | .branch c l r =>
    if c.left q then slice x q (branch x c rows true) l
    else slice x q (branch x c rows false) r

private theorem locate_inside (q : Row) (base : Nat) (t : Shape) :
    base ≤ (locate q base t).1 ∧ (locate q base t).1 < base + t.nodes :=
  inside (List.mem_of_getElem? (reached_column q base t).2)

-- Compare every sampled occurrence with the query independently. This
-- characterizes a leaf's multiplicity, not merely membership of an ID.
theorem matching_rows (x : Data) (q : Row) (rows : List Nat) (base : Nat) (t : Shape) :
    slice x q rows t =
      rows.filter fun i => (locate (x i) base t).1 == (locate q base t).1 := by
  induction t generalizing rows base with
  | leaf => exact (List.filter_eq_self.mpr (by simp [locate])).symm
  | branch c l r il ir =>
    rw [slice]
    cases h : c.left q
    · simp only [Bool.false_eq_true, ite_false]
      rw [ir _ (base+1+l.nodes), branch, List.filter_filter]
      apply List.filter_congr
      intro i _
      have := locate_inside (x i) (base+1) l
      have := locate_inside q (base+1+l.nodes) r
      cases e : c.left (x i) <;> simp [locate, e, h] <;> omega
    · simp only [ite_true]
      rw [il _ (base+1), branch, List.filter_filter]
      apply List.filter_congr
      intro i _
      have := locate_inside (x i) (base+1+l.nodes) r
      have := locate_inside q (base+1) l
      cases e : c.left (x i) <;> simp [locate, e, h] <;> omega

private theorem positive_rows {x : Data} {rows : List Nat} {t : Shape}
    (valid : occupied x rows t) : 0 < rows.length := by
  induction t generalizing rows with
  | leaf => exact valid
  | branch c _ _ il _ =>
    have := il valid.1
    have := total x c rows
    omega

theorem path_budget (x : Data) (q : Row) {rows : List Nat} {t : Shape}
    (valid : occupied x rows t) :
    0 < (slice x q rows t).length ∧ steps q t + (slice x q rows t).length ≤ rows.length := by
  induction t generalizing rows with
  | leaf => exact ⟨valid, by simp [steps, slice]⟩
  | branch c _ _ il ir =>
    have := il valid.1
    have := ir valid.2
    have := positive_rows valid.1
    have := positive_rows valid.2
    have := total x c rows
    cases h : c.left q <;> simp [steps, slice, h] <;> omega

structure Hit where
  column : Nat
  depth : Nat
  count : Nat

-- Attach the local rank and mass at fit. Annotate leaves with depth to
-- model the traversal counter (one increment for each visited split).
def label (x : Data) (rows : List Nat) (first depth : Nat) : Shape → Tree Hit
  | .leaf _ => .leaf ⟨first, depth, rows.length⟩
  | .branch c l r => .branch c
      (label x (branch x c rows true) first (depth+1) l)
      (label x (branch x c rows false) (first+l.leaves) (depth+1) r)

private theorem same_layout (x : Data) (rows : List Nat) (first depth : Nat) (t : Shape) :
    (label x rows first depth t).nodes = t.nodes := by
  induction t generalizing rows first depth with
  | leaf => rfl
  | branch _ _ _ il ir => simp [label, Tree.nodes, il, ir]

theorem labeled_hit (x : Data) (rows : List Nat) (first depth base : Nat) (q : Row) (t : Shape) :
    locate q base (label x rows first depth t) =
      ((locate q base t).1, ⟨first + rank q t, depth + steps q t, (slice x q rows t).length⟩) := by
  induction t generalizing rows first depth base with
  | leaf => rfl
  | branch c _ _ il ir =>
    cases h : c.left q <;>
      simp [label, locate, same_layout, rank, steps, slice, h, il, ir, Nat.add_assoc]

theorem flat_hit (x : Data) (rows : List Nat) (q : Row) (t : Shape) :
    let fitted := label x rows 0 0 t
    let node := (locate q 0 t).1
    walk (emit 0 fitted) q (fitted.depth+1) 0 = some
      (node, ⟨rank q t, steps q t, rows.countP (fun i => (locate (x i) 0 t).1 == node)⟩) := by
  intro fitted node
  rw [(flat_traversal fitted q).2.1, labeled_hit, matching_rows x q rows 0,
    List.countP_eq_length_filter, Nat.zero_add, Nat.zero_add]

-- Verify the depth annotation against the actual number of flat reads,
-- including the last read (a leaf, which does not increment depth).
private theorem enough (x : Data) (q : Row) (t : Shape) (rows : List Nat)
    (before after : List (Node Hit)) (first depth base fuel : Nat)
    (atBase : before.length = base) :
    (walk (before ++ emit base (label x rows first depth t) ++ after) q fuel base).isSome =
      decide (steps q t < fuel) := by
  induction t generalizing rows before after first depth base fuel with
  | leaf =>
    cases fuel with
    | zero => rfl
    | succ n =>
      rw [walk, List.append_assoc, List.getElem?_append_right (Nat.le_of_eq atBase), atBase,
        Nat.sub_self]
      simp [steps, label, emit]
  | branch c l r il ir =>
    cases fuel with
    | zero => simp [walk]
    | succ n =>
      let a := label x (branch x c rows true) first (depth+1) l
      let b := label x (branch x c rows false) (first+l.leaves) (depth+1) r
      let node := Node.split (α := Hit) c (base+1+a.nodes)
      rw [walk, List.append_assoc, List.getElem?_append_right (Nat.le_of_eq atBase), atBase,
        Nat.sub_self]
      simp only [label, emit, List.getElem?_cons_zero, List.cons_append]
      cases h : c.left q
      · have len : (before ++ [node] ++ emit (base+1) a).length = base+1+a.nodes := by
          simp [emit_length, atBase, Nat.add_assoc, Nat.add_comm 1]
        have run := ir (branch x c rows false) _ after (first+l.leaves) (depth+1) _ n len
        simpa [steps, h, node, a, Nat.add_comm 1, List.append_assoc] using run
      · have run := il (branch x c rows true) (before ++ [node])
          (emit (base+1+a.nodes) b ++ after) first (depth+1) (base+1) n (by simp [atBase])
        simpa [steps, h, node, a, b, Nat.add_comm 1, List.append_assoc] using run

theorem path_reads (x : Data) (rows : List Nat) (q : Row) (t : Shape) (fuel : Nat) :
    (walk (emit 0 (label x rows 0 0 t)) q fuel 0).isSome ↔ steps q t < fuel := by
  simpa using congrArg (· = true) (enough x q t rows [] [] 0 0 0 fuel rfl)

def masses : Tree Hit → List Nat
  | .leaf v => [v.count]
  | .branch _ l r => masses l ++ masses r

theorem sample_mass (x : Data) (rows : List Nat) (first depth : Nat) (t : Shape) :
    (masses (label x rows first depth t)).sum = rows.length := by
  induction t generalizing rows first depth with
  | leaf => simp [label, masses]
  | branch c _ _ il ir => simp [label, masses, List.sum_append, il, ir, total]

-- Global embedding addresses skip the number of *leaves*, while the
-- second component of a name includes split nodes in the preorder.
def columns (first : Nat) : List Shape → List (Nat × Nat)
  | [] => []
  | t :: ts => (catalog 0 t).map (first, ·) ++ columns (first+1) ts

def addresses (q : Row) : List Shape → List Nat
  | [] => []
  | t :: ts => rank q t :: (addresses q ts).map (t.leaves + ·)

theorem embedding_size (q : Row) (ts : List Shape) (first : Nat) :
    (addresses q ts).length = ts.length ∧
    (columns first ts).length = (ts.map Tree.leaves).sum := by
  induction ts generalizing first with
  | nil => simp [addresses, columns]
  | cons t ts ih => simp [addresses, columns, catalog_size, (ih (first+1)).1, (ih (first+1)).2]

theorem csr_order (q : Row) (ts : List Shape) : (addresses q ts).Pairwise (· < ·) := by
  induction ts with
  | nil => simp [addresses]
  | cons t ts ih =>
    rw [addresses, List.pairwise_cons]
    constructor
    · intro j hj
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp hj
      have := (reached_column q 0 t).1
      omega
    · exact ih.map _ (by intros; omega)

theorem column_at (q : Row) (ts : List Shape) (first i : Nat) {t : Shape}
    (hit : ts[i]? = some t) :
    let col := ((ts.take i).map Tree.leaves).sum + rank q t
    (addresses q ts)[i]? = some col ∧
      (columns first ts)[col]? = some (first+i, (locate q 0 t).1) := by
  induction ts generalizing i first with
  | nil => simp at hit
  | cons u ts ih =>
    cases i with
    | zero =>
      obtain rfl : u = t := Option.some.inj hit
      obtain ⟨bound, value⟩ := reached_column q 0 u
      simp [addresses, columns, List.getElem?_append_left (show rank q u <
        ((catalog 0 u).map (first, ·)).length by simpa [catalog_size]), value]
    | succ i =>
      obtain ⟨addr, name⟩ := ih (first+1) i hit
      let j := ((ts.take i).map Tree.leaves).sum + rank q t
      have len : ((catalog 0 u).map (first, ·)).length = u.leaves := by simp [catalog_size]
      have pos : ((catalog 0 u).map (first, ·)).length ≤ u.leaves + j := by omega
      simp only [List.take_succ_cons, List.map_cons, List.sum_cons, Nat.add_assoc, addresses,
        List.getElem?_cons_succ, List.getElem?_map, addr, Option.map_some, columns]
      rw [List.getElem?_append_right pos, len, Nat.add_sub_cancel_left, name]
      simp [Nat.add_assoc, Nat.add_comm 1]

theorem row_pointer (ts : List Shape) (queries : List Row) :
    (queries.flatMap (fun q => addresses q ts)).length = queries.length * ts.length := by
  induction queries with
  | nil => simp
  | cons q qs ih =>
    simp [List.flatMap_cons, (embedding_size q ts 0).1, ih, Nat.add_mul, Nat.add_comm]

-- Represent the *computed* percentile position as p / d. No assumption
-- that converting a percentage back into a fraction preserved its bits.
theorem offset_slots {p d n : Nat} (nonempty : 0 < n) (positive : 0 < d)
    (bound : p ≤ (n-1)*d) :
    let lo := p/d
    let hi := if p%d = 0 then lo else lo+1
    lo ≤ hi ∧ hi ≤ lo+1 ∧ hi < n ∧ lo*d ≤ p ∧ p ≤ hi*d := by
  have eq := Nat.div_add_mod p d
  have rem := Nat.mod_lt p positive
  rw [Nat.mul_comm d] at eq
  have lower : p/d ≤ n-1 := by
    apply Classical.byContradiction
    intro bad
    have := Nat.mul_lt_mul_of_pos_right (show n-1 < p/d by omega) positive
    omega
  dsimp only
  split
  · omega
  · have ne : p/d ≠ n-1 := by
      intro h
      rw [h] at eq
      omega
    rw [Nat.succ_mul]
    omega

-- Scores and the computed cutoff share an ordered grid. Use the rounded
-- cutoff itself; interpolating between distinct neighbors can still tie.
def outliers (scores : List Int) (cut : Int) :=
  scores.countP fun s => decide (s < cut)

theorem outlier_iff {sorted : List Int} (order : sorted.Pairwise (· ≤ ·)) (cut : Int)
    {i : Nat} (inside : i < sorted.length) :
    i < outliers sorted cut ↔ sorted[i] < cut := by
  induction sorted generalizing i with
  | nil => simp at inside
  | cons v vs ih =>
    obtain ⟨least, rest⟩ := List.pairwise_cons.mp order
    by_cases lt : v < cut
    · cases i with
      | zero => simp [outliers, lt]
      | succ i =>
        simpa [outliers, List.countP_cons, lt] using ih rest (i := i) (by simpa using inside)
    · have lower (x) (hx : x ∈ v :: vs) : cut ≤ x := by
        rcases List.mem_cons.mp hx with rfl | h
        · omega
        · have := least _ h; omega
      have none : outliers (v :: vs) cut = 0 :=
        List.countP_eq_zero.mpr fun x hx => by simp [lower x hx]
      have := lower _ (List.getElem_mem inside)
      rw [none]
      omega

theorem contamination {scores sorted : List Int} (perm : scores.Perm sorted)
    (order : sorted.Pairwise (· ≤ ·)) (cut : Int) {lo hi : Nat}
    (left : lo ≤ hi) (adjacent : hi ≤ lo+1) (valid : hi < sorted.length)
    (low : sorted[lo]'(by omega) ≤ cut) (high : cut ≤ sorted[hi]) :
    outliers scores cut ≤ hi ∧
    (outliers scores cut ≤ lo ↔ cut = sorted[lo]'(by omega)) ∧
    (sorted[lo]'(by omega) < cut → outliers scores cut = hi) := by
  have same : outliers scores cut = outliers sorted cut := perm.countP_eq _
  have := outlier_iff order cut valid
  have := outlier_iff order cut (show lo < sorted.length by omega)
  omega

theorem tied_cut {scores sorted : List Int} (perm : scores.Perm sorted)
    (order : sorted.Pairwise (· ≤ ·)) {i : Nat} (valid : i < sorted.length) :
    outliers scores sorted[i] = i ↔ ∀ j, (h : j < i) → sorted[j]'(by omega) < sorted[i] := by
  have same : outliers scores sorted[i] = outliers sorted sorted[i] :=
    perm.countP_eq _
  have := outlier_iff order sorted[i] valid
  constructor
  · intro eq j hj
    exact (outlier_iff order _ (show j < sorted.length by omega)).mp (by omega)
  · intro strict
    apply Classical.byContradiction
    intro ne
    have before : outliers sorted sorted[i] < i := by omega
    have := (outlier_iff order sorted[i] (show outliers sorted sorted[i] < sorted.length by omega)).mpr
      (strict _ before)
    omega

end PartitionPaths
