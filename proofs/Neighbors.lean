import LabelIdentity

/- A neighbor is a (distance, training row) pair. Only comparisons matter,
   so distances can be represented by their ranks, with ties assigned equal ranks. -/
namespace Neighbors

-- None is an implicit zero. Some 0 is an explicitly stored zero.
-- Removing only jointly absent columns preserves a left-to-right fold.
-- This argument applies to either accumulator (squares or hypot) and
-- needs no associativity, even if each update rounds.
theorem sparse_distance_fold {α β : Type} [Zero α]
    (pairs : List (Option α × Option α)) (step : β → α → α → β)
    (skip : ∀ s, step s 0 0 = s) (init : β) :
    let visit := fun s (p : Option α × Option α) => step s (p.1.getD 0) (p.2.getD 0)
    (pairs.filter (fun p => p.1.isSome || p.2.isSome)).foldl visit init =
      pairs.foldl visit init := by
  induction pairs generalizing init with
  | nil => rfl
  | cons pair rest ih =>
    rcases pair with ⟨a, b⟩
    cases a <;> cases b <;> simp [skip, ih]

-- The panel scan updates one accumulator for each query. Reading any lane
-- gives the same left fold as scanning that query alone. This does not use
-- associativity or rearrange additions, even for rounded arithmetic.
theorem panel_distance {n : Nat} {α : Type} [Add α] [Mul α]
    (deltas : List (Fin n → α)) (sums : Fin n → α) (lane : Fin n) :
    (deltas.foldl (fun acc d i => acc i + d i * d i) sums) lane =
      (deltas.map (fun d => d lane)).foldl (fun acc d => acc + d*d) (sums lane) := by
  induction deltas generalizing sums with
  | nil => rfl
  | cons d ds ih =>
    simp only [List.foldl_cons, List.map_cons]
    exact ih (fun i => sums i + d i * d i)

-- In scaled squared units, each stored column contributes a pair:
-- its old square in the class norm and its new square in the distance.
-- Each step must remove a term still present and stay within 2^53.
def safeReplacements : List (Nat × Nat) → Nat → Prop
  | [], s => s ≤ 2^53
  | p :: ps, s => p.1 ≤ s ∧ s ≤ 2^53 ∧ safeReplacements ps (s - p.1 + p.2)

private theorem old_squares_bound (terms : List (Nat × Nat)) (bound : Nat)
    (small : ∀ p ∈ terms, p.1 ≤ bound ∧ p.2 ≤ bound) :
    (terms.map Prod.fst).sum ≤ terms.length * bound := by
  induction terms with
  | nil => simp
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
    have head := small p (by simp)
    have rest := ih (fun q h => small q (List.mem_cons_of_mem p h))
    omega

-- `fixed` is the sum for omitted columns. The budget includes room for
-- either square at every stored coordinate. This proves the integer
-- invariant, not floating-point conversion or the final square root.
theorem centroid_replacements (terms : List (Nat × Nat)) (fixed bound : Nat)
    (small : ∀ p ∈ terms, p.1 ≤ bound ∧ p.2 ≤ bound)
    (budget : fixed + terms.length * bound ≤ 2^53) :
    let start := fixed + (terms.map Prod.fst).sum
    safeReplacements terms start ∧
      terms.foldl (fun s p => s - p.1 + p.2) start =
        fixed + (terms.map Prod.snd).sum := by
  induction terms generalizing fixed with
  | nil => simpa [safeReplacements] using budget
  | cons p ps ih =>
    have head := small p (by simp)
    have rest : ∀ q ∈ ps, q.1 ≤ bound ∧ q.2 ≤ bound :=
      fun q h => small q (List.mem_cons_of_mem p h)
    have boundTail := old_squares_bound ps bound rest
    simp only [List.length_cons, Nat.succ_mul] at budget
    have step := ih (fixed + p.2) rest (by omega)
    simp only [List.map_cons, List.sum_cons, List.foldl_cons, safeReplacements]
    rw [show fixed + (p.1 + (ps.map Prod.fst).sum) - p.1 + p.2 =
        fixed + p.2 + (ps.map Prod.fst).sum by omega, ← Nat.add_assoc fixed p.2]
    exact ⟨⟨by omega, by omega, step.1⟩, step.2⟩

def before (query candidate : Nat × Nat) : Bool :=
  decide (candidate.1 < query.1 ∨
    (candidate.1 = query.1 ∧ candidate.2 < query.2))

-- Rebuilding a search tree may change visit order. If it permutes the
-- same (distance, row ID) pairs, every candidate retains its rank, even
-- at a tie and after excluding just the training row that asked.
theorem rebuild_rank (old new : List (Nat × Nat)) (same : old.Perm new)
    (exclude : Option Nat) (candidate : Nat × Nat) :
    (old.filter (fun p => some p.2 != exclude)).countP (before candidate) =
    (new.filter (fun p => some p.2 != exclude)).countP (before candidate) := by
  exact (same.filter (fun p => some p.2 != exclude)).countP_eq (before candidate)

-- Querying a training row explicitly puts its own zero-distance pair
-- back in the pool. One extra slot keeps every previous top-k neighbor,
-- even if earlier duplicate rows win ties and the diagonal is not selected.
theorem extra_graph_edge (pool others : List (Nat × Nat)) (row k : Nat)
    (candidate : Nat × Nat) (same : pool.Perm ((0, row) :: others))
    (selected : others.countP (before candidate) < k) :
    pool.countP (before candidate) < k + 1 := by
  rw [same.countP_eq (before candidate), List.countP_cons]
  split <;> omega

-- Plan the initial buffer for the restored rows. Round up on every
-- halving, including for odd counts. This models doubling, not the
-- actual allocation strategy or resident memory of a particular host.
def initialCells (cells : Nat) : Nat → Nat
  | 0 => cells
  | k + 1 => (initialCells cells k + 1) / 2

-- The result is the least capacity that suffices after k doublings.
theorem initial_cells_minimal (cells k capacity : Nat) :
    initialCells cells k ≤ capacity ↔ cells ≤ 2 ^ k * capacity := by
  induction k generalizing capacity with
  | zero => simp [initialCells]
  | succ k ih =>
    have step : (initialCells cells k + 1) / 2 ≤ capacity ↔
        initialCells cells k ≤ 2 * capacity := by omega
    rw [initialCells, step, ih, Nat.pow_succ, Nat.mul_assoc]

-- After partitioning, k retained rows are at or below the cutoff.
-- A later row at the cutoff loses the tie, even if more rows arrive.
theorem cutoff_safe (kept rest : List (Nat × Nat)) (k cutoff d i : Nat)
    (size : kept.length = k)
    (kept_bound : ∀ p ∈ kept, p.1 ≤ cutoff ∧ p.2 < i)
    (skip : cutoff ≤ d) :
    k ≤ (kept ++ rest).countP (before (d, i)) := by
  have all : kept.countP (before (d, i)) = kept.length := by
    apply List.countP_eq_length.mpr
    intro p hp
    have h := kept_bound p hp
    simp only [before, decide_eq_true_eq]
    omega
  rw [List.countP_append, all, size]
  omega

-- Model rounded squared distances in pixel units as x/den and y/den.
-- Strictly separated integer shells stay ordered if each rounded value
-- is within half a unit of its shell. No ordering follows within a shell.
-- This is conditional on the error bounds, not a proof of IEEE arithmetic.
theorem separated_pixel_shells (a b x y den : Nat)
    (separated : a < b)
    (upper : 2*x < (2*a + 1)*den)
    (lower : (2*b - 1)*den < 2*y) : x < y := by
  have gap : (2*a + 1)*den ≤ (2*b - 1)*den :=
    Nat.mul_le_mul_right den (by omega)
  omega

-- Common-denominator integer weights encode exact rational votes. Multiplying
-- each by the same positive factor preserves both winners and ties.
theorem vote_order (a b scale : Nat) (positive : 0 < scale) :
    scale * a ≤ scale * b ↔ a ≤ b :=
  Nat.mul_le_mul_left_iff positive

-- Pixel differences are signed. Changing the common unit of every pixel
-- multiplies the squared distance by the square of that unit. In particular
-- scaling normalized pixels back by 255 preserves exact distance order.
theorem pixel_units (deltas : List Int) (unit : Int) :
    (deltas.map (fun d => (unit*d) * (unit*d))).sum =
      (unit*unit) * (deltas.map (fun d => d*d)).sum := by
  induction deltas with
  | nil => simp
  | cons d ds ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    grind

-- Different units per feature can reverse that order. Compare (0,t) with
-- A=(0,0) and B=(2,200). For feature variances 5 and 10000, multiply both
-- standardized squared distances by 10000 to work with integers.
theorem scaled_neighbor_flip (t : Int) :
    (4 + (t-200)*(t-200) < t*t ∧ t*t < 8000 + (t-200)*(t-200)) ↔
      101 ≤ t ∧ t ≤ 119 := by
  have expand : (t-200)*(t-200) = t*t - 400*t + 40000 := by grind
  rw [expand]
  omega

-- Factor out a common unit before taking powers. With nonnegative
-- magnitudes and integer p this identity is exact, including for p > 2.
-- It says nothing about how a floating-point root is rounded.
theorem minkowski_units (gaps : List Nat) (unit p : Nat) :
    (gaps.map (fun d => (unit * d) ^ p)).sum =
      unit ^ p * (gaps.map (fun d => d ^ p)).sum := by
  induction gaps with
  | nil => simp
  | cons d ds ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    rw [Nat.mul_pow, Nat.mul_add]

-- Every nonzero-distance neighbor has zero influence when an exact match exists.
def exactVotes (pairs : List (Nat × Nat)) (label : Nat) : Nat :=
  pairs.countP (fun p => decide (p.1 = 0 ∧ p.2 = label))

theorem ignore_distant (near rest : List (Nat × Nat)) (label : Nat)
    (positive : ∀ p ∈ rest, 0 < p.1) :
    exactVotes (near ++ rest) label = exactVotes near label := by
  induction rest with
  | nil => simp
  | cons p ps ih =>
    have hp : p.1 ≠ 0 := Nat.ne_of_gt (positive p (by simp))
    have tail := ih (by
      intro q hq
      exact positive q (List.mem_cons_of_mem _ hq))
    simpa [exactVotes, List.countP_cons, hp] using tail

-- Radius classification uses two different widths. The decoder may
-- have a final outlier slot, but the vote and probability arrays never
-- do. Keys here retain exact identity across the optional extension.
def decoder (keys : List Nat) (outlier : Nat) :=
  if outlier ∈ keys then keys else keys ++ [outlier]

theorem retained_vote (keys : List Nat) (outlier i : Nat) (inside : i < keys.length) :
    (decoder keys outlier)[i]? = keys[i]? := by
  unfold decoder
  split
  · rfl
  · exact List.getElem?_append_left inside

-- idxOf returns the input length for an absent key, which is exactly
-- the extra slot. A known fallback instead uses its training position.
theorem fallback_key (keys : List Nat) (outlier : Nat) :
    (decoder keys outlier)[keys.idxOf outlier]? = some outlier := by
  by_cases h : outlier ∈ keys
  · have inside := List.idxOf_lt_length_iff.mpr h
    rw [retained_vote keys outlier _ inside, List.getElem?_eq_getElem inside,
      List.getElem_idxOf inside]
  · rw [decoder, ite_eq_right h, List.idxOf_eq_length h,
      List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]
    rfl

def emptyRow (keys : List Nat) (outlier : Nat) :=
  (List.range keys.length).map fun i => if i = keys.idxOf outlier then 1 else 0

theorem fallback_columns {keys : List Nat} (distinct : keys.Nodup) (outlier : Nat) :
    emptyRow keys outlier = keys.map (fun x => if x = outlier then 1 else 0) := by
  unfold emptyRow
  apply List.ext_getElem
  · simp
  intro i _ hi
  have valid : i < keys.length := by simpa using hi
  have eq : i = keys.idxOf outlier ↔ keys[i] = outlier := by
    constructor
    · intro h
      subst i
      exact List.getElem_idxOf valid
    · intro h
      rw [← h, distinct.idxOf_getElem i valid]
  simp only [List.getElem_map, List.getElem_range, eq]

theorem fallback_mass {keys : List Nat} (distinct : keys.Nodup) (outlier : Nat) :
    (emptyRow keys outlier).sum = if outlier ∈ keys then 1 else 0 := by
  rw [fallback_columns distinct]
  induction keys with
  | nil => simp
  | cons a rest ih =>
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp distinct
    rw [List.map_cons, List.sum_cons, ih tail]
    by_cases same : a = outlier
    · subst a
      simp [fresh]
    · simp [same, Ne.symm same]

-- `most_frequent` chooses the first maximum of encoded training
-- counts, so equal frequencies are broken by the original key order.
theorem frequent_fallback {keys ys : List Nat} (ordered : keys.Pairwise (· < ·))
    (known : ys ⊆ keys) (nonempty : 0 < keys.length) :
    let bins := ys.map (ClassColumns.slot keys)
    let best := Selection.bestIndex (fun j => bins.count j) keys.length
    ∃ winner, keys[best]? = some winner ∧ ∀ x ∈ keys,
      ys.count x ≤ ys.count winner ∧ (ys.count x = ys.count winner → winner ≤ x) := by
  intro bins best
  have count (i : Nat) (hi : i < keys.length) : bins.count i = ys.count keys[i] := by
    have hits := LabelIdentity.class_count ordered known (List.getElem_mem hi)
    rwa [ClassColumns.ordered_slot ordered (List.getElem?_eq_getElem hi)] at hits
  obtain ⟨valid, max⟩ := Selection.best_index (fun j => bins.count j) keys.length nonempty
  refine ⟨keys[best], List.getElem?_eq_getElem valid, ?_⟩
  intro x hx
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
  have atMost := max i hi
  rw [count i hi, count best valid] at atMost
  refine ⟨by omega, ?_⟩
  intro tie
  have le : best ≤ i := atMost.2 (by rw [tie])
  rcases Nat.lt_or_eq_of_le le with lt | eq
  · exact Nat.le_of_lt (ordered.rel_getElem_of_lt valid hi lt)
  · subst i
    exact Nat.le_refl _

-- DBSCAN sorts rows by one coordinate. If a row is within the full radius,
-- its signed displacement d cannot fall outside the inclusive search window.
theorem radius_window (d radius rest : Int) (hr : 0 ≤ radius) (hs : 0 ≤ rest)
    (inside : d*d + rest ≤ radius*radius) :
    -radius ≤ d ∧ d ≤ radius := by
  constructor
  · by_cases h : -radius ≤ d
    · exact h
    have := Int.mul_pos (show 0 < -d-radius by omega) (show 0 < -d+radius by omega)
    grind
  · by_cases h : d ≤ radius
    · exact h
    have := Int.mul_pos (show 0 < d-radius by omega) (show 0 < d+radius by omega)
    grind

-- In a separated DBSCAN column, every magnitude is at most inner or
-- at least outer. Neighbors agree on which side of the radius they
-- occupy, regardless of signs. Thus their first outer column agrees too.
theorem radius_strict_gap (a b radius inner outer rest : Int)
    (hr : 0 ≤ radius) (hs : 0 ≤ rest)
    (inside : (a-b)*(a-b) + rest ≤ radius*radius)
    (cut : inner ≤ radius ∧ radius < outer)
    (gap : radius < outer - inner)
    (ha : a.natAbs ≤ inner ∨ outer ≤ a.natAbs)
    (hb : b.natAbs ≤ inner ∨ outer ≤ b.natAbs) :
    radius < a.natAbs ↔ radius < b.natAbs := by
  have := radius_window (a-b) radius rest hr hs inside
  omega

-- A KD-tree can prune the entire opposite branch only when the split
-- plane is strictly farther than the current radius. Equality can be a tie.
theorem prune_far_branch (query pivot point r rest : Int) (hr : 0 ≤ r) (hs : 0 ≤ rest)
    (far : (query + r < pivot ∧ pivot ≤ point) ∨ (pivot < query - r ∧ point ≤ pivot)) :
    r*r < (point-query)*(point-query) + rest := by
  by_cases inside : (point-query)*(point-query) + rest ≤ r*r
  · have := radius_window (point-query) r rest hr hs inside
    omega
  · omega

-- At total mass zero a DBSCAN neighborhood may still reach the core
-- threshold. Its complement then carries at least as much negative mass.
-- Each flag says whether the corresponding row is in the closed ball.
theorem neighborhood_balance (rows : List (Bool × Int)) (minimum : Int)
    (cancel : (rows.map Prod.snd).sum = 0) :
    minimum ≤ ((rows.filter Prod.fst).map Prod.snd).sum ↔
      ((rows.filter (fun p => !p.1)).map Prod.snd).sum ≤ -minimum := by
  have partition : ((rows.filter Prod.fst).map Prod.snd).sum +
      ((rows.filter (fun p => !p.1)).map Prod.snd).sum = (rows.map Prod.snd).sum := by
    clear cancel
    induction rows with
    | nil => simp
    | cons p rest ih =>
      rcases p with ⟨flag, w⟩
      cases flag <;> simp <;> omega
  omega

-- LOF compares the mean density of neighbors to the query's own density.
-- In common-denominator units this inequality says that when all neighbors
-- are at least as dense, the ratio is at least one (for positive denominator).
theorem density_ratio (neighbors : List Nat) (localDensity : Nat)
    (denser : ∀ d ∈ neighbors, localDensity ≤ d) :
    neighbors.length * localDensity ≤ neighbors.sum := by
  induction neighbors with
  | nil => simp
  | cons d ds ih =>
    have h := denser d (by simp)
    have tail := ih (fun v hv => denser v (List.mem_cons_of_mem _ hv))
    simp only [List.length_cons, List.sum_cons, Nat.add_mul, Nat.one_mul]
    omega

-- In label propagation, dividing all neighbor contributions by k
-- cancels when the class scores are normalized to a distribution.
theorem normalized_vote (votes total k : Nat) :
    (k * votes) * total = votes * (k * total) := by
  grind

-- One spreading step mixes a neighbor score with a fixed seed.
-- For two different starting states at the same node, only the
-- propagated part of their difference survives the update.
theorem soft_clamp_delta (left right seed a unit : Int) :
    (a*left + (unit-a)*seed) - (a*right + (unit-a)*seed) =
    a*(left-right) := by
  grind

-- In a missing-data distance, the total number of features p is common
-- to every donor. After clearing the positive overlap counts m and n,
-- only the observed sums of squares per shared coordinate decide order.
theorem shared_distance_order (a b m n p : Nat) (hp : 0 < p) :
    (p*a)*n ≤ (p*b)*m ↔ a*n ≤ b*m := by
  rw [Nat.mul_assoc, Nat.mul_assoc, Nat.mul_le_mul_left_iff hp]

end Neighbors
