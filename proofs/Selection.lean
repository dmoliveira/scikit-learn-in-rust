import Std

namespace Selection

-- In best_candidate only comparisons of the computed finite means matter.
-- Give better scores higher ranks (reverse the ranks for minimization).
-- Candidates can be positions, so equal configurations need not be identical.
def winner {α : Type} (rank : α → Int) (first : α) (rest : List α) : α :=
  rest.foldl (fun best x => if rank best < rank x then x else best) first

def FirstBest {α : Type} (rank : α → Int) (order : List α) (best : α) : Prop :=
  ∃ left right, order = left ++ best :: right ∧
    (∀ x ∈ left, rank x < rank best) ∧ (∀ x ∈ right, rank x ≤ rank best)

-- The scan returns an actual candidate. Earlier entries are strictly worse;
-- later entries may tie. This includes ties reached after changing the leader.
theorem first_best {α : Type} (rank : α → Int) (first : α) (rest : List α) :
    FirstBest rank (first :: rest) (winner rank first rest) := by
  suffices scan : ∀ seen best, FirstBest rank seen best →
      FirstBest rank (seen ++ rest) (winner rank best rest) by
    exact scan [first] first ⟨[], [], rfl, by simp, by simp⟩
  induction rest with
  | nil => simp [winner]
  | cons x xs ih =>
    intro seen best h
    obtain ⟨left, right, rfl, earlier, later⟩ := h
    rw [show winner rank best (x :: xs) =
      winner rank (if rank best < rank x then x else best) xs from rfl]
    rw [show (left ++ best :: right) ++ x :: xs =
      ((left ++ best :: right) ++ [x]) ++ xs by simp]
    apply ih
    split
    · refine ⟨left ++ best :: right, [], rfl, ?_, by simp⟩
      grind
    · refine ⟨left, right ++ [x], by simp, earlier, ?_⟩
      grind

private theorem maximum_rank {α : Type} {rank : α → Int} {order : List α} {best : α}
    (h : FirstBest rank order best) :
    best ∈ order ∧ ∀ x ∈ order, rank x ≤ rank best := by
  obtain ⟨left, right, rfl, earlier, later⟩ := h
  exact ⟨by simp, by grind⟩

-- With indices in increasing order, "first" means the smallest index.
theorem ordered_max (score : Nat → Int) (j : Nat) (js : List Nat)
    (sorted : (j :: js).Pairwise (· < ·)) :
    let best := winner score j js
    best ∈ j :: js ∧ ∀ k ∈ j :: js,
      score k ≤ score best ∧ (score k = score best → best ≤ k) := by
  obtain ⟨left, right, order, earlier, later⟩ := first_best score j js
  dsimp only
  rw [order] at sorted ⊢
  have greater := (List.pairwise_cons.mp (List.pairwise_append.mp sorted).2.1).1
  exact ⟨by simp, by grind⟩

-- Grid search scans the dense range of candidate positions. Scores
-- belong to positions, even if the underlying parameters are equal.
def bestIndex (score : Nat → Int) (k : Nat) :=
  winner score 0 (List.range' 1 (k-1))

theorem best_index (score : Nat → Int) (k : Nat) (positive : 0 < k) :
    let j := bestIndex score k
    j < k ∧ ∀ i < k, score i ≤ score j ∧ (score i = score j → j ≤ i) := by
  have ids : 0 :: List.range' 1 (k-1) = List.range k := by
    cases k with
    | zero => omega
    | succ k => rw [List.range_eq_range']; rfl
  have best := ordered_max score 0 (List.range' 1 (k-1))
    (by rw [ids]; exact List.pairwise_lt_range)
  simpa only [ids, List.mem_range, bestIndex] using best

-- Permuting an explicit grid cannot change a unique winner when each
-- candidate keeps its score. No assumption about how scores were computed.
theorem unique_winner_perm {α : Type} (rank : α → Int) (a b : α) (xs ys : List α)
    (perm : (a :: xs).Perm (b :: ys))
    (unique : ∀ x ∈ a :: xs, rank x = rank (winner rank a xs) → x = winner rank a xs) :
    winner rank b ys = winner rank a xs := by
  obtain ⟨ha, ma⟩ := maximum_rank (first_best rank a xs)
  obtain ⟨hb, mb⟩ := maximum_rank (first_best rank b ys)
  have fromB := perm.mem_iff.mpr hb
  exact unique _ fromB (Int.le_antisymm (ma _ fromB) (mb _ (perm.mem_iff.mp ha)))

-- The positive label need not be the larger one. For inclusive binary
-- cutoffs, only responses in [lo, hi) can distinguish the two predictions.
theorem cutoff_interval {α : Type} (neg pos : α) (distinct : neg ≠ pos)
    (scores : List Int) (lo hi : Int) (ordered : lo ≤ hi) :
    scores.map (fun s => if lo ≤ s then pos else neg) =
      scores.map (fun s => if hi ≤ s then pos else neg) ↔
    ∀ s ∈ scores, s < lo ∨ hi ≤ s := by
  rw [List.map_inj_left]
  grind

-- validate_partitions uses a single bitmap for both sides of a split.
-- None means rejection. The caller checks for empty lists separately.
def markRows (n : Nat) : List Nat → (Nat → Bool) → Option (Nat → Bool)
  | [], seen => some seen
  | i :: rows, seen =>
    if i < n ∧ seen i = false then
      markRows n rows (fun j => if j = i then true else seen j)
    else none

theorem mark_exact (n : Nat) (rows : List Nat) (seen : Nat → Bool) :
    markRows n rows seen =
      if rows.Nodup ∧ ∀ i ∈ rows, i < n ∧ seen i = false then
        some (fun j => if j ∈ rows then true else seen j)
      else none := by
  induction rows generalizing seen with
  | nil => simp [markRows]
  | cons i rows ih =>
    simp only [markRows, List.nodup_cons]
    split
    · rw [ih]
      split <;> split
      · congr 1
        funext j
        grind
      all_goals grind
    · grind

-- Joint uniqueness rejects duplicates within either side AND overlap.
-- Clearing only the visited indices restores an empty bitmap, so the next
-- fold may legitimately reuse any of these rows. Omitted rows are allowed.
theorem partition_scan (n : Nat) (train test : List Nat) :
    let rows := train ++ test
    (markRows n rows (fun _ => false)).map
      (fun seen => rows.foldl (fun s i j => if j = i then false else s j) seen) =
    if rows.Nodup ∧ ∀ i ∈ rows, i < n then some (fun _ => false) else none := by
  have clear (rows : List Nat) (seen : Nat → Bool) (j : Nat) :
      rows.foldl (fun s i k => if k = i then false else s k) seen j =
        if j ∈ rows then false else seen j := by
    induction rows generalizing seen with
    | nil => simp
    | cons i rows ih =>
      rw [List.foldl_cons, ih]
      grind
  dsimp only
  rw [mark_exact]
  simp only [and_true]
  split
  · rw [Option.map_some]
    congr 1
    funext j
    rw [clear]
    split <;> simp_all
  · rfl

-- A chain of output columns and an index of live ring slots both need
-- surjectivity, even though validation only checks bounds and repeats.
theorem index_permutation (n : Nat) (order : List Nat) :
    (order.length = n ∧ order.Nodup ∧ ∀ j ∈ order, j < n) ↔
      order.Perm (List.range n) := by
  constructor
  · rintro ⟨size, unique, inside⟩
    apply (List.perm_ext_iff_of_nodup unique List.nodup_range).mpr
    intro j
    refine ⟨fun h => List.mem_range.mpr (inside j h), ?_⟩
    intro valid
    apply Decidable.byContradiction
    intro missing
    have longer : (j :: order).Nodup := List.nodup_cons.mpr ⟨missing, unique⟩
    have tooMany := longer.length_le_of_subset (l₂ := List.range n) (by
      intro i hi
      rcases List.mem_cons.mp hi with rfl | h
      · exact valid
      · exact List.mem_range.mpr (inside i h))
    simp [size] at tooMany
    omega
  · intro perm
    exact ⟨by simpa using perm.length_eq, perm.symm.nodup List.nodup_range,
      fun _ h => List.mem_range.mp (perm.subset h)⟩

-- ChainOrder::Explicit uses the same fresh bitmap as a single split.
theorem chain_order (n : Nat) (order : List Nat) :
    (order.length = n ∧ (markRows n order (fun _ => false)).isSome) ↔
      order.Perm (List.range n) := by
  rw [← index_permutation, mark_exact]
  simp only [and_true]
  split <;> simp_all

-- time_series_split: division leaves the remainder in the first training
-- window. Every fold has data on both sides, leaves the requested gap,
-- and stays within the rows even when the last window ends exactly at n.
theorem time_window (n count gap fold : Nat) (enough : count < n) (hf : fold < count)
    (valid : gap < n - count * (n / (count + 1))) :
    let size := n / (count + 1)
    let start := n - count * size + fold * size
    0 < start - gap ∧ 0 < size ∧ (fold + 1 = count → start + size = n) ∧
      ∀ i ∈ List.range (start - gap), ∀ j ∈ List.range' start size, i + gap < j ∧ j < n := by
  have size := Nat.div_pos enough (Nat.succ_pos count)
  have bound := Nat.mul_le_mul_right (n / (count + 1)) hf
  rw [Nat.succ_mul] at bound
  have last (h : fold + 1 = count) :
      fold * (n / (count + 1)) + n / (count + 1) = count * (n / (count + 1)) := by
    rw [← Nat.succ_mul, Nat.succ_eq_add_one, h]
  simp only [List.mem_range, List.mem_range'_1]
  refine ⟨by omega, size, ?_, ?_⟩
  · intro h
    have := last h
    omega
  · intros
    omega

-- group_k_fold chooses the shortest test list, breaking ties by fold ID.
-- Use the same strict scan as above, with smaller loads ranked higher.
def lightest (k : Nat) (bins : Nat → List Nat) :=
  bestIndex (fun f => -((bins f).length : Int)) k

private theorem lightest_spec (k : Nat) (bins : Nat → List Nat) (positive : 0 < k) :
    let f := lightest k bins
    f < k ∧ ∀ j < k, (bins f).length ≤ (bins j).length ∧
      ((bins f).length = (bins j).length → f ≤ j) := by
  have best := best_index (fun f => -((bins f).length : Int)) k positive
  refine ⟨best.1, fun j hj => ?_⟩
  have := best.2 j hj
  unfold lightest
  omega

def placeGroup (k : Nat) (bins : Nat → List Nat) (block : List Nat) (f : Nat) :=
  if f = lightest k bins then bins f ++ block else bins f

-- Count occurrences, not just membership: a duplicated row would bias a
-- validation score even if it never appeared on both sides of a split.
def groupRows (n : Nat) (group : Nat → Nat) (key : Nat) :=
  (List.range n).filter (fun i => group i == key)

private theorem group_counts (n k : Nat) (group : Nat → Nat) (keys : List Nat)
    (bins : Nat → List Nat) (positive : 0 < k) (unique : keys.Nodup) :
    ∃ dest : Nat → Nat, (∀ g, dest g < k) ∧ ∀ f i,
      (((keys.map (groupRows n group)).foldl (placeGroup k) bins) f).count i =
        (bins f).count i + if i < n ∧ group i ∈ keys ∧ dest (group i) = f then 1 else 0 := by
  induction keys generalizing bins with
  | nil => exact ⟨fun _ => 0, fun _ => positive, by simp⟩
  | cons g rest ih =>
    obtain ⟨fresh, nodup⟩ := List.nodup_cons.mp unique
    obtain ⟨dest, valid, count⟩ := ih (placeGroup k bins (groupRows n group g)) nodup
    refine ⟨fun key => if key = g then lightest k bins else dest key, ?_, ?_⟩
    · intro key
      dsimp only
      split
      · exact (lightest_spec k bins positive).1
      · exact valid key
    · intro f i
      have add : (groupRows n group g).Nodup := List.nodup_range.filter _
      have copies : (groupRows n group g).count i =
          if i < n ∧ group i = g then 1 else 0 := by
        simpa [groupRows] using add.count (a := i)
      rw [List.map_cons, List.foldl_cons, count]
      by_cases chosen : f = lightest k bins <;>
        by_cases key : group i = g <;> simp [placeGroup, chosen, key, copies, fresh] <;> omega

-- The keys can occur in any order, including a seeded shuffle followed
-- by a size sort. Each distinct group gets one destination. Sorting the
-- test rows and taking their complement (from_test_folds) gives exactly
-- the counts of a partition by that destination, for every row and fold.
theorem group_partition (n k : Nat) (group : Nat → Nat) (keys : List Nat)
    (positive : 0 < k) (unique : keys.Nodup) (covers : ∀ i < n, group i ∈ keys) :
    let bins := (keys.map (groupRows n group)).foldl (placeGroup k) (fun _ => [])
    ∃ dest : Nat → Nat, (∀ g, dest g < k) ∧ ∀ f i,
      let test := (bins f).mergeSort
      let train := (List.range n).filter (fun j => !test.contains j)
      test.count i = (if i < n ∧ dest (group i) = f then 1 else 0) ∧
      train.count i = (if i < n ∧ dest (group i) ≠ f then 1 else 0) := by
  obtain ⟨dest, valid, count⟩ := group_counts n k group keys (fun _ => []) positive unique
  intro bins
  refine ⟨dest, valid, fun f i => ?_⟩
  intro test train
  have held : test.count i = if i < n ∧ dest (group i) = f then 1 else 0 := by
    rw [(List.mergeSort_perm (bins f) _).count_eq i]
    by_cases hi : i < n
    · simpa [hi, covers i hi] using count f i
    · simpa [hi] using count f i
  have marked : i ∈ test ↔ i < n ∧ dest (group i) = f := by
    rw [← List.count_pos_iff, held]
    split <;> omega
  have nd : train.Nodup := List.nodup_range.filter _
  refine ⟨held, ?_⟩
  rw [nd.count]
  by_cases hi : i < n <;> simp [train, marked, hi]

-- Before all k folds are occupied, the lowest empty index wins. After
-- any placement the largest load exceeds the smallest by at most one
-- largest group: only the previous minimum can have increased.
theorem group_fold_loads (k bound : Nat) (blocks : List (List Nat)) (positive : 0 < k)
    (sizes : ∀ block ∈ blocks, 0 < block.length ∧ block.length ≤ bound) :
    let out := blocks.foldl (placeGroup k) (fun _ => [])
    ∀ i < k, (0 < (out i).length ↔ i < blocks.length) ∧
      ∀ j < k, (out i).length ≤ (out j).length + bound := by
  suffices scan : ∀ (bins : Nat → List Nat) (used : Nat),
      (∀ i < k, 0 < (bins i).length ↔ i < used) →
      (∀ i < k, ∀ j < k, (bins i).length ≤ (bins j).length + bound) →
      let out := blocks.foldl (placeGroup k) bins
      ∀ i < k, (0 < (out i).length ↔ i < used + blocks.length) ∧
        ∀ j < k, (out i).length ≤ (out j).length + bound by
    simpa using scan (fun _ => []) 0 (by simp) (by simp)
  induction blocks with
  | nil =>
    intro bins used filled spread
    exact fun i hi => ⟨filled i hi, spread i hi⟩
  | cons block rest ih =>
    intro bins used filled spread
    obtain ⟨nonempty, small⟩ := sizes block List.mem_cons_self
    obtain ⟨inside, least⟩ := lightest_spec k bins positive
    have next (h : used < k) : lightest k bins = used := by
      have := least used h
      have := filled used h
      have := filled _ inside
      omega
    rw [List.length_cons, List.foldl_cons, ← Nat.add_assoc, Nat.add_right_comm used rest.length 1]
    apply ih (fun b hb => sizes b (List.mem_cons_of_mem _ hb))
    · intro i hi
      have := filled i hi
      unfold placeGroup
      grind only [List.length_append]
    · intro i hi j hj
      have := spread i hi j hj
      have := (least j hj).1
      unfold placeGroup
      grind only [List.length_append]

-- Model lookup by position in the fitted vocabulary. The Rust binary
-- search additionally requires a consistent ordering on those labels.
-- LabelEncoder rejects the whole request on an unknown, preserving order
-- and repetitions when every lookup succeeds.
theorem label_roundtrip {α : Type} [DecidableEq α] (classes labels : List α) :
    ((labels.mapM classes.idxOf?).bind fun ids => ids.mapM fun i => classes[i]?) =
      if ∀ x ∈ labels, x ∈ classes then some labels else none := by
  induction labels with
  | nil => simp
  | cons x xs ih =>
    cases h : classes.idxOf? x with
    | none => simp [h, List.idxOf?_eq_none_iff.mp h]
    | some i =>
      obtain ⟨hi, hx, _⟩ := List.idxOf?_eq_some_iff.mp h
      have mem : x ∈ classes := hx ▸ List.getElem_mem hi
      cases codes : xs.mapM classes.idxOf? <;>
        simp [h, mem, codes, List.getElem?_eq_getElem hi, hx] at ih ⊢ <;> grind

-- Filtering a stable sort to one tie group recovers the exact input
-- sequence. Neither the IDs nor the payloads need to be distinct.
theorem stable_filter {A : Type} {le : A → A → Bool} (rows : List A) (same : A → Bool)
    (trans : ∀ a b c, le a b → le b c → le a c)
    (total : ∀ a b, (le a b || le b a) = true)
    (tied : ∀ a b, same a → same b → le a b) :
    (rows.mergeSort le).filter same = rows.filter same := by
  have ordered : (rows.filter same).Pairwise (fun i j => le i j = true) :=
    List.pairwise_filter.mpr (List.pairwise_of_forall tied)
  have kept := List.sublist_mergeSort (xs := rows) trans total ordered List.filter_sublist
  have sub := kept.filter same
  rw [List.filter_filter] at sub
  simp only [Bool.and_self] at sub
  exact (sub.eq_of_length ((List.mergeSort_perm rows _).filter same).length_eq.symm).symm

private theorem strict_after_dedup (ids : List Nat) (sorted : ids.Pairwise (· ≤ ·)) :
    ids.eraseDups.Pairwise (· < ·) := by
  cases h : ids with
  | nil => simp
  | cons i rest =>
    rw [h] at sorted
    obtain ⟨lo, tail⟩ := List.pairwise_cons.mp sorted
    rw [List.eraseDups_cons, List.pairwise_cons]
    constructor
    · intro j hj
      obtain ⟨mem, ne⟩ := List.mem_filter.mp (List.mem_eraseDups.mp hj)
      exact Nat.lt_of_le_of_ne (lo j mem) (Ne.symm (by simpa using ne))
    · exact strict_after_dedup _ (tail.filter _)
termination_by ids.length
decreasing_by
  rw [h, List.length_cons]
  exact Nat.lt_succ_of_le (List.length_filter_le _ _)

-- MultiLabelBinarizer instead ignores unknowns. Sorting and deduplicating
-- successful lookups gives valid CSR order and exactly the known members
-- of this row, including when all labels were unknown.
theorem multilabel_columns {α : Type} [DecidableEq α] (classes row : List α)
    (distinct : classes.Nodup) :
    let ids := row.filterMap classes.idxOf?
    let cols := (ids.mergeSort (fun i j => decide (i ≤ j))).eraseDups
    cols.Pairwise (· < ·) ∧ ∀ i, i ∈ cols ↔ ∃ x ∈ row, classes[i]? = some x := by
  constructor
  · apply strict_after_dedup
    simpa using List.pairwise_mergeSort (le := fun i j : Nat => decide (i ≤ j))
      (by simp; omega) (by simp; omega) (row.filterMap classes.idxOf?)
  · intro i
    simp only [List.mem_eraseDups, List.mem_mergeSort, List.mem_filterMap]
    apply exists_congr
    intro x
    rw [List.idxOf?_eq_some_iff, List.getElem?_eq_some_iff]
    refine and_congr_right fun _ => ⟨fun ⟨h, eq, _⟩ => ⟨h, eq⟩, ?_⟩
    rintro ⟨h, eq⟩
    refine ⟨h, eq, ?_⟩
    intro j lt e
    exact (Nat.ne_of_lt lt) (distinct.getElem_inj.mp (e.trans eq.symm))

-- LabelBinarizer's sparse_argmax scans only the sorted stored columns.
-- Once a column is skipped the counter can never move past that gap.
def firstGap (cols : List Nat) (start : Nat) :=
  cols.foldl (fun gap j => if j = gap then gap + 1 else gap) start

private theorem skip_gap (cols : List Nat) (start : Nat) (absent : start ∉ cols) :
    firstGap cols start = start := by
  induction cols with
  | nil => rfl
  | cons j js ih =>
    simp only [List.mem_cons, not_or] at absent
    simpa [firstGap, Ne.symm absent.1] using ih absent.2

theorem first_gap (cols : List Nat) (start : Nat) (sorted : cols.Pairwise (· < ·))
    (lo : ∀ j ∈ cols, start ≤ j) :
    start ≤ firstGap cols start ∧ firstGap cols start ∉ cols ∧
    ∀ j, start ≤ j → j < firstGap cols start → j ∈ cols := by
  induction cols generalizing start with
  | nil => simp [firstGap]
  | cons j js ih =>
    obtain ⟨later, tail⟩ := List.pairwise_cons.mp sorted
    by_cases hit : j = start
    · subst j
      have next := ih (start + 1) tail (fun k hk => later k hk)
      rw [show firstGap (start :: js) start = firstGap js (start + 1) by simp [firstGap]]
      grind
    · have head := lo j List.mem_cons_self
      have absent : start ∉ j :: js := by
        intro mem
        rcases List.mem_cons.mp mem with eq | rest
        · exact hit eq.symm
        · exact Nat.not_lt_of_le head (later start rest)
      rw [skip_gap _ _ absent]
      exact ⟨by omega, absent, by intros; omega⟩

-- Compare the best stored value with the first omitted zero. A stored
-- zero can beat it on index. A full row must never acquire a synthetic zero.
def sparseMax (score : Nat → Int) (width : Nat) (cols : List Nat) : Nat :=
  match cols with
  | [] => 0
  | j :: js =>
    let gap := firstGap (j :: js) 0
    let best := winner score j js
    if gap < width ∧ (score best < 0 ∨ (score best = 0 ∧ gap < best)) then gap else best

-- The result satisfies the dense first-maximum specification for every
-- nonempty width, including an entirely implicit row and all-negative rows.
theorem sparse_argmax (score : Nat → Int) (width : Nat) (cols : List Nat)
    (positive : 0 < width) (sorted : cols.Pairwise (· < ·))
    (bounded : ∀ j ∈ cols, j < width) (zero : ∀ j < width, j ∉ cols → score j = 0) :
    let best := sparseMax score width cols
    best < width ∧ ∀ k < width, score k ≤ score best ∧ (score k = score best → best ≤ k) := by
  cases cols with
  | nil =>
    simp only [sparseMax]
    exact ⟨positive, by grind⟩
  | cons j js =>
    obtain ⟨stored, visited⟩ := ordered_max score j js sorted
    have inside := bounded _ stored
    obtain ⟨_, absent, earlier⟩ := first_gap (j :: js) 0 sorted (fun _ _ => Nat.zero_le _)
    have missing (k : Nat) (hk : k ∉ j :: js) : firstGap (j :: js) 0 ≤ k := by
      exact Nat.le_of_not_lt (fun h => hk (earlier k (Nat.zero_le _) h))
    simp only [sparseMax]
    split
    · rename_i choose
      have := zero _ choose.1 absent
      refine ⟨choose.1, ?_⟩
      intro k hk
      by_cases seen : k ∈ j :: js
      · have := visited k seen
        omega
      · exact ⟨by rw [zero k hk seen]; omega, fun _ => missing k seen⟩
    · refine ⟨inside, ?_⟩
      intro k hk
      by_cases seen : k ∈ j :: js
      · exact visited k seen
      · have := missing k seen
        rw [zero k hk seen]
        omega

end Selection
