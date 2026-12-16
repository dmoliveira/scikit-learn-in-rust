import Sampling

namespace SearchRanks

-- The inputs are *positions* in the evaluated table, not parameter values.
-- Larger integer keys represent better already-computed mean scores. A
-- stable descending argsort breaks ties by increasing original position.
abbrev Before (score : Nat → Nat) (i j : Nat) :=
  score j ≤ score i ∧ (score j = score i → i ≤ j)

def Stable (score : Nat → Nat) (n : Nat) (order : List Nat) :=
  order.Perm (List.range n) ∧ order.Pairwise (Before score)

-- An independent specification uses both fields in an ordinary merge
-- sort. Any stable argsort has exactly this result, including the ties.
def reference (score : Nat → Nat) (n : Nat) :=
  (List.range n).mergeSort fun i j => decide (Before score i j)

theorem stable_order (score : Nat → Nat) (n : Nat) (order : List Nat) :
    Stable score n order ↔ order = reference score n := by
  have sorted : Stable score n (reference score n) := by
    refine ⟨List.mergeSort_perm _ _, ?_⟩
    unfold reference
    apply List.Pairwise.imp (fun h => of_decide_eq_true h)
    apply List.pairwise_mergeSort
    · simp only [decide_eq_true_eq, Before]
      intros; omega
    · simp only [Bool.or_eq_true, decide_eq_true_eq, Before]
      intros; omega
  constructor
  · intro h
    apply (h.1.trans sorted.1.symm).eq_of_pairwise _ h.2 sorted.2
    unfold Before
    intros; omega
  · rintro rfl
    exact sorted

-- Specification: one plus the number of strictly better candidates.
-- Repetitions count separately, so the rank after a tie can skip numbers.
def rank (score : Nat → Nat) (ids : List Nat) (i : Nat) :=
  ids.countP (fun j => decide (score i < score j)) + 1

private theorem prefix_count (score : Nat → Nat) (front : List Nat) (i : Nat)
    (rest : List Nat) (sorted : (front ++ i :: rest).Pairwise (fun a b => score b ≤ score a)) :
    rank score (front ++ i :: rest) i =
      front.countP (fun j => decide (score i < score j)) + 1 := by
  have tail := (List.pairwise_cons.mp (List.pairwise_append.mp sorted).2.1).1
  have zero : (i :: rest).countP (fun j => decide (score i < score j)) = 0 := by
    rw [List.countP_eq_zero]
    simp only [decide_eq_true_eq, Nat.not_lt, List.forall_mem_cons]
    exact ⟨Nat.le_refl _, tail⟩
  rw [rank, List.countP_append, zero, Nat.add_zero]

-- Adjacent equal keys write a zero marker. A new group writes its
-- one-based sorted position. The running maximum carries the last marker.
private theorem next_rank (score : Nat → Nat) (front : List Nat) (i j : Nat) (rest : List Nat)
    (sorted : (front ++ i :: j :: rest).Pairwise (fun a b => score b ≤ score a)) :
    max (rank score (front ++ i :: j :: rest) i)
        (if score i = score j then 0 else front.length + 2) =
      rank score (front ++ i :: j :: rest) j := by
  by_cases equal : score i = score j
  · simp [equal, rank]
  obtain ⟨_, after, cross⟩ := List.pairwise_append.mp sorted
  have le := (List.pairwise_cons.mp after).1 j (by simp)
  have strict : score j < score i := by omega
  have count : (front ++ [i]).countP (fun t => decide (score j < score t)) =
      (front ++ [i]).length := by
    rw [List.countP_eq_length]
    intro t ht
    apply decide_eq_true
    rcases List.mem_append.mp ht with h | h
    · exact Nat.lt_of_lt_of_le strict (cross t h i (by simp))
    · simpa only [List.mem_singleton.mp h] using strict
  have next := prefix_count score (front ++ [i]) j rest (by simpa using sorted)
  rw [count] at next
  simp only [List.append_assoc, List.cons_append, List.nil_append, List.length_append,
    List.length_singleton] at next
  rw [ite_eq_right equal, next, prefix_count score front i _ sorted]
  exact Nat.max_eq_right (Nat.le_trans (Nat.succ_le_succ List.countP_le_length) (by omega))

def run (score : Nat → Nat) (i position current : Nat) : List Nat → List (Nat × Nat)
  | [] => [(i, current)]
  | j :: rest =>
    let marker := if score i = score j then 0 else position + 1
    (i, current) :: run score j (position + 1) (max current marker) rest

def scan (score : Nat → Nat) : List Nat → List (Nat × Nat)
  | [] => []
  | i :: rest => run score i 1 1 rest

-- Only descending order is needed for the ranks. Stability matters
-- separately, when the first sorted position is used for the refit.
theorem rank_scan (score : Nat → Nat) (order : List Nat)
    (sorted : order.Pairwise (fun i j => score j ≤ score i)) :
    scan score order = order.map (fun i => (i, rank score order i)) := by
  have suffix (front : List Nat) (i : Nat) (rest : List Nat)
      (h : (front ++ i :: rest).Pairwise (fun a b => score b ≤ score a)) :
      run score i (front.length + 1) (rank score (front ++ i :: rest) i) rest =
        (i :: rest).map (fun j => (j, rank score (front ++ i :: rest) j)) := by
    induction rest generalizing front i with
    | nil => rfl
    | cons j js ih =>
      rw [run, List.map_cons, next_rank score front i j js h]
      congr 1
      simpa using ih (front ++ [i]) j (by simpa using h)
  cases order with
  | nil => rfl
  | cons i rest =>
    have start := suffix [] i rest sorted
    rw [prefix_count score [] i rest sorted] at start
    exact start

-- `ranks[order] = ...` writes into arbitrary previous contents.
def write (initial : Nat → Nat) (cell : Nat × Nat) (i : Nat) :=
  if i = cell.1 then cell.2 else initial i

def table (score : Nat → Nat) (order : List Nat) (initial : Nat → Nat) :=
  (scan score order).foldl write initial

private theorem scatter (ids : List Nat) (values initial : Nat → Nat) (i : Nat) :
    (ids.map (fun j => (j, values j))).foldl write initial i =
      if i ∈ ids then values i else initial i := by
  induction ids generalizing initial with
  | nil => simp
  | cons j js ih =>
    rw [List.map_cons, List.foldl_cons, ih]
    by_cases hit : i = j <;> simp [write, hit]

theorem rank_table (score : Nat → Nat) (n : Nat) (order : List Nat)
    (perm : order.Perm (List.range n)) (sorted : order.Pairwise (fun i j => score j ≤ score i))
    (initial : Nat → Nat) (i : Nat) :
    table score order initial i =
      if i < n then rank score (List.range n) i else initial i := by
  rw [table, rank_scan score order sorted, scatter]
  simp only [perm.mem_iff, List.mem_range, rank, perm.countP_eq]

private theorem cell {score : Nat → Nat} {n : Nat} {order : List Nat}
    (stable : Stable score n order) (initial : Nat → Nat) {i : Nat} (hi : i < n) :
    table score order initial i = rank score (List.range n) i := by
  rw [rank_table score n order stable.1 (stable.2.imp fun h => h.1), ite_eq_left hi]

-- A candidate strictly between two levels is unnecessary: the higher
-- candidate itself witnesses the difference in the opponent counts.
private theorem strict_rank (score : Nat → Nat) (ids : List Nat) (i j : Nat)
    (present : i ∈ ids) (higher : score j < score i) :
    rank score ids i < rank score ids j := by
  have mono (xs : List Nat) :
      xs.countP (fun k => decide (score i < score k)) ≤
      xs.countP (fun k => decide (score j < score k)) := by
    induction xs with
    | nil => simp
    | cons k ks ih =>
      simp only [List.countP_cons, decide_eq_true_eq]
      split <;> split <;> omega
  obtain ⟨front, rest, rfl⟩ := List.mem_iff_append.mp present
  have := mono front
  have := mono rest
  simp only [rank, List.countP_append, List.countP_cons, decide_eq_true_eq, higher,
    Nat.lt_irrefl, ↓reduceIte]
  omega

theorem rank_comparison (score : Nat → Nat) (n : Nat) (order : List Nat)
    (stable : Stable score n order) (initial : Nat → Nat) (i j : Nat) (hi : i < n) (hj : j < n) :
    (table score order initial i < table score order initial j ↔ score j < score i) ∧
    (table score order initial i = table score order initial j ↔ score i = score j) := by
  rw [cell stable initial hi, cell stable initial hj]
  have greater := strict_rank score (List.range n) i j (List.mem_range.mpr hi)
  have smaller := strict_rank score (List.range n) j i (List.mem_range.mpr hj)
  by_cases same : score i = score j
  · simp [rank, same]
  · omega

abbrev best (score : Nat → Nat) (n : Nat) :=
  Selection.bestIndex (fun i => (score i : Int)) n

-- Connect argsort[0] to the independent strict scan in Selection.
theorem stable_refit (score : Nat → Nat) (n : Nat) (order : List Nat)
    (stable : Stable score n order) (nonempty : 0 < n) :
    order.head? = some (best score n) := by
  obtain ⟨valid, top⟩ := Selection.best_index (fun i => (score i : Int)) n nonempty
  have present : best score n ∈ order := stable.1.mem_iff.mpr (List.mem_range.mpr valid)
  cases order with
  | nil => simp at present
  | cons i rest =>
    have inside := List.mem_range.mp (stable.1.mem_iff.mp (List.mem_cons_self (a := i)))
    obtain ⟨le, tie⟩ := top i inside
    rw [List.head?_cons]
    rcases List.mem_cons.mp present with h | h
    · rw [h]
    · obtain ⟨ge, first⟩ := (List.pairwise_cons.mp stable.2).1 _ h
      congr 1
      unfold best at *
      omega

theorem first_rank_one (score : Nat → Nat) (n : Nat) (order : List Nat)
    (stable : Stable score n order) (nonempty : 0 < n) (initial : Nat → Nat) :
    let j := best score n
    j < n ∧ table score order initial j = 1 ∧
      ∀ i < n, table score order initial i = 1 ↔ score i = score j ∧ j ≤ i := by
  intro j
  obtain ⟨valid, top⟩ := Selection.best_index (fun i => (score i : Int)) n nonempty
  change j < n at valid
  have one : table score order initial j = 1 := by
    rw [cell stable initial valid, rank]
    suffices (List.range n).countP (fun k => decide (score j < score k)) = 0 by omega
    rw [List.countP_eq_zero]
    intro i hi
    rw [decide_eq_true_eq, Nat.not_lt]
    exact Int.ofNat_le.mp (top i (List.mem_range.mp hi)).1
  refine ⟨valid, one, ?_⟩
  intro i hi
  have tied := (rank_comparison score n order stable initial i j hi valid).2
  rw [one] at tied
  exact ⟨fun h => ⟨tied.mp h, (top i hi).2 (congrArg Int.ofNat (tied.mp h))⟩,
    fun h => tied.mpr h.1⟩

-- Encode equal numeric means alike (including signed zeros), allowing
-- both infinities in their numerical order. Missing means have a separate
-- key below every defined value; no subtraction from a minimum is needed.
def key (means : Nat → Option Nat) (i : Nat) :=
  match means i with
  | none => 0
  | some v => v + 1

theorem missing_rank (means : Nat → Option Nat) (n : Nat) (order : List Nat)
    (stable : Stable (key means) n order) (initial : Nat → Nat) (i : Nat)
    (valid : i < n) (missing : means i = none) :
    table (key means) order initial i =
      (List.range n).countP (fun j => (means j).isSome) + 1 := by
  rw [cell stable initial valid, rank]
  congr 1
  apply List.countP_congr
  intro j _
  cases h : means j <;> simp [key, missing, h]

theorem missing_winner (means : Nat → Option Nat) (n : Nat) (nonempty : 0 < n) :
    means (best (key means) n) = none ↔ ∀ i < n, means i = none := by
  obtain ⟨valid, top⟩ := Selection.best_index (fun i => (key means i : Int)) n nonempty
  refine ⟨?_, fun all => all _ valid⟩
  intro absent i hi
  have le : key means i ≤ key means (best (key means) n) := Int.ofNat_le.mp (top i hi).1
  cases h : means i <;> simp [key, h, absent] at le ⊢

theorem all_missing (means : Nat → Option Nat) (n : Nat) (order : List Nat)
    (stable : Stable (key means) n order) (nonempty : 0 < n) (initial : Nat → Nat)
    (absent : ∀ i < n, means i = none) :
    order.head? = some 0 ∧ ∀ i < n, table (key means) order initial i = 1 := by
  obtain ⟨_, _, winners⟩ := first_rank_one _ _ _ stable nonempty initial
  have ranks (i : Nat) (hi : i < n) : table (key means) order initial i = 1 := by
    rw [missing_rank means n order stable initial i hi (absent i hi)]
    have zero : (List.range n).countP (fun j => (means j).isSome) = 0 := by
      rw [List.countP_eq_zero]
      intro j hj
      simp [absent j (List.mem_range.mp hj)]
    rw [zero]
  have first := ((winners 0 nonempty).mp (ranks 0 nonempty)).2
  exact ⟨(stable_refit _ _ _ stable nonempty).trans (congrArg some (Nat.eq_zero_of_le_zero first)),
    ranks⟩

-- Read both fields at the winning position. Looking up the first equal
-- parameter dictionary would be wrong for repeated values or stochastic fits.
def result {α : Type} (params : List α) (means : Nat → Option Nat) (order : List Nat) :
    Option (Nat × α × Option Nat) := do
  let index ← order.head?
  let value ← params[index]?
  return (index, value, means index)

theorem refit_row {α : Type} (params : List α) (means : Nat → Option Nat)
    (order : List Nat) (stable : Stable (key means) params.length order)
    (nonempty : 0 < params.length) (initial : Nat → Nat) :
    ∃ j p, result params means order = some (j, p, means j) ∧ params[j]? = some p ∧
      table (key means) order initial j = 1 ∧
      ∀ i < j, 1 < table (key means) order initial i := by
  obtain ⟨inside, one, first⟩ := first_rank_one _ _ _ stable nonempty initial
  refine ⟨_, _, ?_, List.getElem?_eq_getElem inside, one, ?_⟩
  · simp [result, stable_refit _ _ _ stable nonempty, List.getElem?_eq_getElem inside]
  · intro i earlier
    have hi := Nat.lt_trans earlier inside
    have ne : table (key means) order initial i ≠ 1 :=
      fun h => Nat.not_le.mpr earlier ((first i hi).mp h).2
    rw [cell stable initial hi, rank] at ne ⊢
    omega

-- A finite sampled search reports a draw index, with exactly one origin
-- in the original space. Distribution draws need only the row theorem.
theorem drawn_refit {α : Type} (grid : List α) (budget : Nat) (plan : Sampling.Plan grid.length)
    (ids : List Nat) (means : Nat → Option Nat) (order : List Nat)
    (nonempty : 0 < grid.length) (positive : 0 < budget)
    (done : Sampling.subset grid.length (min budget grid.length) plan = some ids)
    (stable : Stable (key means) ids.length order) (initial : Nat → Nat) :
    let params := ids.map (fun i => grid[i]?)
    ∃ j origin p, result params means order = some (j, some p, means j) ∧
      table (key means) order initial j = 1 ∧ grid[origin]? = some p ∧
      ∀ i, ids[i]? = some origin ↔ i = j := by
  have len := (Sampling.subset_positions _ _ _ _ (Nat.min_le_right _ _) done).1
  have pos : 0 < ids.length := by omega
  obtain ⟨origin, value, _, found, picked, unique, _⟩ :=
    Sampling.sampled_refit grid budget plan ids (fun i => (key means i : Int))
      nonempty positive done
  refine ⟨_, origin, value, ?_, (first_rank_one _ _ _ stable pos initial).2.1, found, unique⟩
  simp only [result, stable_refit _ _ _ stable pos, Option.bind_eq_bind, Option.bind_some,
    best, picked, Option.pure_def]

-- GridSearchCV iterates a Cartesian product in sorted key order. Store
-- widths and digits fastest first (last key first), as in Sampling.decode.
-- An empty dictionary contributes exactly the singleton empty assignment.
def expand (width : Nat) (slower : List (List Nat)) :=
  slower.flatMap (fun ds => (List.range width).map (fun d => d :: ds))

def product : List Nat → List (List Nat)
  | [] => [[]]
  | width :: widths => expand width (product widths)

private theorem product_size (widths : List Nat) : (product widths).length = widths.prod := by
  have size (w : Nat) (rows : List (List Nat)) : (expand w rows).length = w * rows.length := by
    induction rows with
    | nil => simp [expand]
    | cons a rows ih =>
      simp only [expand, List.flatMap_cons, List.length_append, List.length_map,
        List.length_range, List.length_cons, Nat.mul_succ] at ih ⊢
      omega
  induction widths with
  | nil => rfl
  | cons w ws ih => rw [product, size, ih, List.prod_cons]

private theorem expanded_at (w q d : Nat) (rows : List (List Nat)) (ds : List Nat)
    (hit : rows[q]? = some ds) (valid : d < w) :
    (expand w rows)[w * q + d]? = some (d :: ds) := by
  induction rows generalizing q with
  | nil => simp at hit
  | cons a rows ih =>
    cases q with
    | zero =>
      have eq : a = ds := Option.some.inj hit
      subst a
      rw [expand, List.flatMap_cons, Nat.mul_zero, Nat.zero_add,
        List.getElem?_append_left (by simpa using valid), List.getElem?_map,
        List.getElem?_range valid, Option.map_some]
    | succ q =>
      rw [List.getElem?_cons_succ] at hit
      rw [expand, List.flatMap_cons, Nat.mul_succ, List.getElem?_append_right (by simp; omega),
        List.length_map, List.length_range, show w * q + w + d - w = w * q + d by omega]
      exact ih q hit

theorem cartesian_position (widths : List Nat) (i : Nat) (valid : i < widths.prod) :
    (product widths)[i]? = some (Sampling.decode i widths) := by
  induction widths generalizing i with
  | nil =>
    have zero : i = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ valid)
    rw [zero]; rfl
  | cons w ws ih =>
    rw [List.prod_cons] at valid
    have pos : 0 < w := Nat.pos_of_ne_zero (fun h => by simp [h] at valid)
    have found := expanded_at w (i / w) (i % w) (product ws) _
      (ih (i / w) (Nat.div_lt_of_lt_mul valid)) (Nat.mod_lt _ pos)
    rw [Nat.div_add_mod] at found
    exact found

-- Preserve the input order of the dictionaries, even if two describe
-- equal values. The block number and local digits identify a position.
def enumerate (tag : Nat) : List (List Nat) → List (Nat × List Nat)
  | [] => []
  | ws :: blocks => (product ws).map (fun ds => (tag, ds)) ++ enumerate (tag+1) blocks

private theorem grid_size (tag : Nat) (blocks : List (List Nat)) :
    (enumerate tag blocks).length = (blocks.map List.prod).sum := by
  induction blocks generalizing tag with
  | nil => rfl
  | cons w ws ih => simp [enumerate, product_size, ih]

private theorem located (blocks : List (List Nat)) (b start tag : Nat) (ws : List Nat)
    (found : blocks[b]? = some ws) :
    ∃ offset, (Sampling.offsets start (blocks.map List.prod))[b]? = some (start + offset) ∧
      ∀ d < ws.prod, (enumerate tag blocks)[offset+d]? = some (tag+b, Sampling.decode d ws) := by
  induction blocks generalizing b start tag with
  | nil => simp at found
  | cons a blocks ih =>
    cases b with
    | zero =>
      have eq : a = ws := Option.some.inj found
      subst a
      refine ⟨0, by simp [Sampling.offsets], ?_⟩
      intro d valid
      rw [enumerate, Nat.zero_add, List.getElem?_append_left (by simpa [product_size] using valid),
        List.getElem?_map, cartesian_position ws d valid, Option.map_some, Nat.add_zero]
    | succ b =>
      obtain ⟨offset, base, get⟩ := ih b (start + a.prod) (tag+1) found
      refine ⟨a.prod + offset, ?_, ?_⟩
      · simpa [Sampling.offsets, Nat.add_assoc] using base
      · intro d valid
        rw [enumerate, List.getElem?_append_right (by simp [product_size]; omega),
          List.length_map, product_size, Nat.add_assoc, Nat.add_sub_cancel_left, get d valid]
        rw [show tag + 1 + b = tag + (b+1) by omega]

def lookup (blocks : List (List Nat)) (i : Nat) : Option (Nat × List Nat) := do
  let widths := blocks.map List.prod
  let b := Sampling.block 0 i widths
  let base ← (Sampling.offsets 0 widths)[b]?
  let ws ← blocks[b]?
  return (b, Sampling.decode (i - base) ws)

theorem grid_entry (blocks : List (List Nat)) (i : Nat) (inside : i < (blocks.map List.prod).sum) :
    lookup blocks i = (enumerate 0 blocks)[i]? := by
  obtain ⟨base, width, offset, hit, _, lo, hi⟩ :=
    Sampling.grid_block 0 i (blocks.map List.prod) (by omega) (by omega)
  rw [List.getElem?_map] at hit
  obtain ⟨ws, found, rfl⟩ := Option.map_eq_some_iff.mp hit
  obtain ⟨localBase, addr, get⟩ := located _ _ 0 0 _ found
  rw [offset, Nat.zero_add] at addr
  have exactBase := Option.some.inj addr
  have entry := get (i-base) (by omega)
  rw [show localBase + (i-base) = i by omega, Nat.zero_add] at entry
  simp only [lookup, offset, found, Option.bind_eq_bind, Option.bind_some, Option.pure_def, entry]

theorem full_budget_order (blocks : List (List Nat)) (budget : Nat) (draw : Sampling.Draw)
    (covers : (blocks.map List.prod).sum ≤ budget) :
    let n := (blocks.map List.prod).sum
    (Sampling.subset n (min budget n) (.replace draw)).map
        (fun ids => ids.map (lookup blocks)) = some ((enumerate 0 blocks).map some) := by
  intro n
  rw [Sampling.full_grid n budget draw covers, Option.map_some]
  congr 1
  apply List.ext_getElem?
  intro i
  by_cases valid : i < n
  · rw [List.getElem?_map, List.getElem?_range valid, Option.map_some, grid_entry blocks i valid,
      List.getElem?_map, List.getElem?_eq_getElem (by rw [grid_size]; exact valid)]
    rfl
  · rw [List.getElem?_eq_none (by simp; omega), List.getElem?_eq_none (by
      rw [List.length_map, grid_size]; exact Nat.le_of_not_lt valid)]

end SearchRanks
