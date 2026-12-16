import SearchRanks

namespace AdaptiveGrid

-- Give each evaluated row a permanent ID in evaluation order. Even two
-- identical penalties in one grid may have different warm starts. Freeze
-- all computed rows along the actual trace; no independence is assumed.
open SearchRanks (Before Stable reference)

def descending (α : Nat → Nat) (i j : Nat) := decide (α j ≤ α i)

def extend (α : Nat → Nat) (order : List Nat) (n width : Nat) :=
  (order ++ List.range' n width).mergeSort (descending α)

private theorem trans (α : Nat → Nat) (i j k : Nat) :
    descending α i j = true → descending α j k = true → descending α i k = true := by
  simp only [descending, decide_eq_true_eq]
  omega

private theorem total (α : Nat → Nat) (i j : Nat) :
    (descending α i j || descending α j i) = true := by
  simp only [descending, Bool.or_eq_true, decide_eq_true_eq]
  omega

-- Stability is needed across rounds, not just inside each newly drawn
-- grid. Extracting any one penalty commutes with the stable sort.
theorem equal_penalties (α : Nat → Nat) (order : List Nat) (n width value : Nat) :
    let same := fun i => decide (α i = value)
    (extend α order n width).filter same =
      order.filter same ++ (List.range' n width).filter same := by
  intro same
  let rows := order ++ List.range' n width
  have sorted : (rows.filter same).Pairwise (fun i j => descending α i j = true) := by
    apply List.pairwise_filter.mpr
    apply List.pairwise_of_forall
    simp [same, descending]
    grind
  have kept := List.sublist_mergeSort (xs := rows) (trans α) (total α) sorted List.filter_sublist
  have sub := kept.filter same
  rw [List.filter_filter] at sub
  simp only [Bool.and_self] at sub
  rw [← List.filter_append]
  exact (sub.eq_of_length ((List.mergeSort_perm rows _).filter same).length_eq.symm).symm

variable {α : Nat → Nat} {n width : Nat} {order : List Nat}

-- A running stable sort by penalty alone implements a single global sort
-- by descending penalty and then increasing evaluation ID.
theorem extend_order (prior : Stable α n order) (width : Nat) :
    Stable α (n + width) (extend α order n width) := by
  refine ⟨?_, ?_⟩
  · unfold extend
    apply (List.mergeSort_perm _ _).trans
    rw [List.range_add, List.range'_eq_map_range]
    exact prior.1.append_right _
  · have sorted : (extend α order n width).Pairwise (fun i j => α j ≤ α i) :=
      (List.pairwise_mergeSort (trans α) (total α) _).imp fun h => of_decide_eq_true h
    apply sorted.and
    apply List.pairwise_iff_forall_sublist.mpr
    intro i j pair same
    have inBlock : [i,j].Sublist ((extend α order n width).filter (fun k => decide (α k = α i))) :=
      by simpa [same] using pair.filter (fun k => decide (α k = α i))
    rw [equal_penalties] at inBlock
    have ids : (order.filter (fun k => decide (α k = α i)) ++
        (List.range' n width).filter (fun k => decide (α k = α i))).Pairwise (· ≤ ·) := by
      refine List.pairwise_append.mpr ⟨?_, ?_, ?_⟩
      · apply List.pairwise_filter.mpr
        apply prior.2.imp
        simp only [Before, decide_eq_true_eq]
        grind
      · exact ((List.pairwise_lt_range' 1).imp fun h => Nat.le_of_lt h).filter _
      · intro a ha b hb
        have earlier := List.mem_range.mp (prior.1.subset (List.mem_filter.mp ha).1)
        obtain ⟨k, _, eq⟩ := List.mem_range'.mp (List.mem_filter.mp hb).1
        omega
    exact List.pairwise_iff_forall_sublist.mp ids inBlock

def history (α : Nat → Nat) (width : Nat) : Nat → List Nat
  | 0 => []
  | r+1 => extend α (history α width r) (r * width) width

theorem history_order (α : Nat → Nat) (width rounds : Nat) :
    Stable α (rounds * width) (history α width rounds) := by
  induction rounds with
  | zero => simp [Stable, history]
  | succ r ih => rw [history, Nat.succ_mul]; exact extend_order ih _

theorem history_replay (α : Nat → Nat) (width rounds : Nat) :
    history α width rounds = reference α (rounds * width) :=
  (SearchRanks.stable_order _ _ _).mp (history_order α width rounds)

-- Cache the fold vector and its mean together, and sort the records,
-- never the two arrays separately. `evaluate` names the result at a
-- particular occurrence, not a function of the penalty alone.
def cache (α : Nat → Nat) (evaluate : Nat → A) (width : Nat) : Nat → List (Nat × A)
  | 0 => []
  | r+1 =>
    let added := (List.range' (r * width) width).map fun i => (i, evaluate i)
    (cache α evaluate width r ++ added).mergeSort (fun x y => descending α x.1 y.1)

theorem cached_path (α : Nat → Nat) (evaluate : Nat → A) (width rounds : Nat) :
    cache α evaluate width rounds =
      (history α width rounds).map fun i => (i, evaluate i) := by
  induction rounds with
  | zero => rfl
  | succ rounds ih =>
    rw [cache, ih, history, extend, ← List.map_append]
    symm
    apply List.map_mergeSort
    intros
    rfl

theorem cached_means (α : Nat → Nat) (folds : Nat → A) (mean : A → B) (width rounds : Nat) :
    (cache α (fun i => (folds i, mean (folds i))) width rounds).map (fun row => row.2.2) =
      ((reference α (rounds * width)).map folds).map mean := by
  rw [cached_path, history_replay, List.map_map, List.map_map]
  rfl

-- The comparison row belongs to the report only. Its score can be
-- higher than every penalized score or be undefined.
theorem report_rows (α : Nat → Nat) (width rounds : Nat) (row : Nat → A) (baseline : A) :
    let path := history α width rounds
    let report := path.map row ++ [baseline]
    report.length = rounds * width + 1 ∧ report[rounds * width]? = some baseline ∧
      report.take (rounds * width) = (reference α (rounds * width)).map row := by
  have len := (history_order α width rounds).1.length_eq
  rw [List.length_range] at len
  intro path report
  have size : (path.map row).length = rounds * width := by simp [path, len]
  unfold report
  refine ⟨by simp [size], ?_, ?_⟩
  · rw [← size, List.getElem?_append_right (by omega), Nat.sub_self]
    rfl
  · rw [List.take_append_of_le_length (by omega), List.take_of_length_le (by omega)]
    rw [show path = _ from history_replay α width rounds]

-- Each *position* now has a computed score rank. Zero is reserved for
-- nonfinite means; strictly positive ranks preserve all finite ties.
abbrev Summary := Option (Nat × Nat)

def visit (score : Nat → Nat) (s : Summary) (i : Nat) : Summary :=
  if score i = 0 then s else
    match s with
    | none => some (i,i)
    | some (b,_) => some ((if score b ≤ score i then i else b),i)

def scan (score : Nat → Nat) (n : Nat) :=
  (List.range n).foldl (visit score) none

def Result (score : Nat → Nat) (n b last : Nat) : Prop :=
  b ≤ last ∧ last < n ∧ 0 < score b ∧ 0 < score last ∧
    ∀ i < n, 0 < score i →
      i ≤ last ∧ score i ≤ score b ∧ (score i = score b → i ≤ b)

private def Invariant (score : Nat → Nat) (n : Nat) : Summary → Prop
  | none => ∀ i < n, score i = 0
  | some (b,last) => Result score n b last

private theorem invariant (score : Nat → Nat) (n : Nat) :
    Invariant score n (scan score n) := by
  induction n with
  | zero => simp [scan, Invariant]
  | succ n ih =>
    rw [scan, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    change Invariant score (n+1) (visit score (scan score n) n)
    cases h : scan score n with
    | none =>
      rw [h, Invariant] at ih
      simp only [visit]
      split
      · rw [Invariant]
        intro i hi
        rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hi) with rfl | lt
        · assumption
        · exact ih i lt
      · rw [Invariant]
        refine ⟨by omega, by omega, by omega, by omega, ?_⟩
        intro i hi pos
        by_cases eq : i = n
        · subst i; omega
        · have := ih i (by omega); omega
    | some pair =>
      obtain ⟨b,last⟩ := pair
      rw [h, Invariant] at ih
      obtain ⟨bl, ln, pb, pl, before⟩ := ih
      simp only [visit]
      split
      · rw [Invariant]
        refine ⟨bl, by omega, pb, pl, ?_⟩
        intro i hi pos
        exact before i (by by_cases h : i = n <;> grind) pos
      · split
        · rw [Invariant]
          refine ⟨by omega, by omega, by omega, by omega, ?_⟩
          intro i hi pos
          by_cases eq : i = n
          · subst i; omega
          · have := before i (by omega) pos; omega
        · rw [Invariant]
          refine ⟨by omega, by omega, pb, by omega, ?_⟩
          intro i hi pos
          by_cases eq : i = n
          · subst i; omega
          · have := before i (by omega) pos; omega

variable {score : Nat → Nat} {b last : Nat}

theorem no_finite (score : Nat → Nat) (n : Nat) :
    scan score n = none ↔ ∀ i < n, score i = 0 := by
  have inv := invariant score n
  cases h : scan score n with
  | none => rw [h, Invariant] at inv; exact iff_of_true rfl inv
  | some pair =>
    obtain ⟨b,last⟩ := pair
    rw [h, Invariant] at inv
    obtain ⟨bl, lt, pos, _⟩ := inv
    exact iff_of_false (by simp) (fun all => (Nat.ne_of_gt pos) (all b (by omega)))

theorem finite_scan (found : scan score n = some (b,last)) : Result score n b last := by
  have inv := invariant score n
  rwa [found, Invariant] at inv

-- The specification determines both fields, even when an arbitrary
-- number of positions share the highest finite score.
theorem scan_iff : scan score n = some (b,last) ↔ Result score n b last := by
  refine ⟨finite_scan, fun specified => ?_⟩
  obtain ⟨bl, ln, pb, pl, rows⟩ := specified
  cases h : scan score n with
  | none =>
    have := (no_finite _ _).mp h last ln
    omega
  | some pair =>
    obtain ⟨w,endPos⟩ := pair
    obtain ⟨we, en, pw, pe, seen⟩ := finite_scan h
    have := rows w (by omega) pw
    have := seen b (by omega) pb
    have := rows endPos en pe
    have := seen last ln pl
    simp only [Option.some.injEq, Prod.mk.injEq]
    omega

def atPos (order : List Nat) (rank : Nat → Nat) (i : Nat) :=
  (order[i]?.map rank).getD 0

private theorem read_pos {i : Nat} (h : i < order.length) (rank : Nat → Nat) :
    atPos order rank i = rank order[i] := by
  simp [atPos, h]

-- A reference decision directly on the original evaluations: maximize
-- finite score, minimize penalty, then prefer the most recent occurrence.
theorem chosen_row (stable : Stable α n order) (rank : Nat → Nat)
    (found : scan (atPos order rank) n = some (b,last)) :
    ∃ w < n, order[b]? = some w ∧ 0 < rank w ∧
      ∀ j < n, 0 < rank j → rank j ≤ rank w ∧
        (rank j = rank w → α w ≤ α j ∧ (α w = α j → j ≤ w)) := by
  obtain ⟨bl, lt, pb, _, rows⟩ := finite_scan found
  have len : order.length = n := by simpa using stable.1.length_eq
  have hb : b < order.length := by omega
  rw [read_pos hb] at pb
  refine ⟨order[b], List.mem_range.mp (stable.1.subset (List.getElem_mem hb)),
    List.getElem?_eq_getElem hb, pb, ?_⟩
  intro j hj pos
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp (stable.1.symm.subset (List.mem_range.mpr hj))
  have atRow := rows i (by omega)
  rw [read_pos hi, read_pos hb] at atRow
  obtain ⟨_, maximum, tie⟩ := atRow pos
  refine ⟨maximum, fun eq => ?_⟩
  rcases Nat.eq_or_lt_of_le (tie eq) with rfl | before
  · simp
  · exact List.pairwise_iff_getElem.mp stable.2 i b hi hb before

-- An earlier finite winner remains available. In particular, a round
-- where every new fit fails cannot turn success into an empty search.
theorem retained_winner (prior : Stable α n order) (rank : Nat → Nat)
    (found : scan (atPos order rank) n = some (b,last)) (width : Nat) :
    let next := extend α order n width
    ∃ w e, scan (atPos next rank) (n+width) = some (w,e) ∧
      atPos order rank b ≤ atPos next rank w := by
  intro next
  obtain ⟨id, valid, lookup, pos, _⟩ := chosen_row prior rank found
  have stable : Stable α (n+width) next := extend_order prior width
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp
    (stable.1.symm.subset (List.mem_range.mpr (show id < n + width by omega)))
  have len : next.length = n + width := by simpa using stable.1.length_eq
  cases h : scan (atPos next rank) (n+width) with
  | none =>
    have absent := (no_finite _ _).mp h i (by omega)
    rw [read_pos hi] at absent
    omega
  | some pair =>
    obtain ⟨w,e⟩ := pair
    refine ⟨w, e, rfl, ?_⟩
    have row := (finite_scan h).2.2.2.2 i (by omega)
    rw [read_pos hi] at row
    simpa [atPos, lookup] using (row pos).2.1

-- There is no lookup by penalty value after selection. Read the saved
-- score vector or refit parameter by the winning row of the report.
theorem selected_payload (found : scan score order.length = some (b,last))
    (payload : Nat → A) (baseline : A) :
    (order.map payload ++ [baseline])[b]? = order[b]?.map payload ∧
      b < order.length := by
  obtain ⟨bl, lt, _⟩ := finite_scan found
  rw [List.getElem?_append_left (by simp; omega), List.getElem?_map]
  exact ⟨rfl, by omega⟩

-- Only a finite row somewhere to the right permits moving the upper
-- endpoint one position left. Neither immediate neighbor must be finite.
def upper (b last : Nat) := if b = 0 ∨ b = last then b else b - 1

theorem upper_neighbor (found : scan score n = some (b,last)) :
    upper b last < b ↔ 0 < b ∧ ∃ j < n, b < j ∧ 0 < score j := by
  obtain ⟨bl, ln, _, pl, rows⟩ := finite_scan found
  unfold upper
  constructor
  · intro lt
    exact ⟨by split at lt <;> omega, last, ln, by split at lt <;> omega, pl⟩
  · rintro ⟨positive, j, jn, bj, pj⟩
    have := (rows j jn pj).1
    split <;> omega

theorem failed_suffix (found : scan score n = some (b,last)) :
    last = b ↔ ∀ j < n, b < j → score j = 0 := by
  obtain ⟨bl, ln, _, pl, rows⟩ := finite_scan found
  constructor
  · intro eq j jn bj
    apply Classical.byContradiction
    intro ne
    have := (rows j jn (by omega)).1
    omega
  · intro fail
    apply Classical.byContradiction
    intro ne
    have := fail last ln (by omega)
    omega

-- Penalties are now positive magnitude codes in sorted order. `lower`
-- is the rounded extension (one hundredth of the last penalty in Rust);
-- if it rounds to zero, use the least positive magnitude instead.
def bounds (penalty lower : Nat → Nat) (n b last : Nat) :=
  if b+1 = n then (penalty b, max 1 (lower (penalty b)))
  else (penalty (upper b last), penalty (b+1))

theorem next_bracket (found : scan score n = some (b,last))
    (penalty lower : Nat → Nat) (positive : ∀ i < n, 0 < penalty i)
    (sorted : ∀ i j, i ≤ j → j < n → penalty j ≤ penalty i)
    (smaller : ∀ x, lower x ≤ x) :
    let next := bounds penalty lower n b last
    upper b last ≤ b ∧ b ≤ upper b last + 1 ∧
      0 < next.2 ∧ next.2 ≤ penalty b ∧ penalty b ≤ next.1 ∧
      (b+1 < n → next.2 = penalty (b+1)) ∧
      (b+1 = n → next.1 = penalty b ∧ next.2 = max 1 (lower (penalty b))) := by
  obtain ⟨bl, ln, _⟩ := finite_scan found
  have left : upper b last ≤ b ∧ b ≤ upper b last + 1 := by unfold upper; split <;> omega
  have pb := positive b (by omega)
  have down := smaller (penalty b)
  unfold bounds
  split
  · dsimp only
    omega
  · have pn := positive (b+1) (by omega)
    have := sorted b (b+1) (by omega) (by omega)
    have := sorted (upper b last) b left.1 (by omega)
    dsimp only
    omega

-- Rounding can collapse adjacent points. Repetitions are allowed but
-- the baseline must remain the only zero in the reported penalties.
def clip (lo hi x : Nat) := min hi (max lo x)

theorem positive_grid (lo hi : Nat) (pos : 0 < lo) (ordered : lo ≤ hi) (xs : List Nat) :
    let grid := xs.map (clip lo hi)
    grid.length = xs.length ∧ (∀ x ∈ grid, 0 < x ∧ lo ≤ x ∧ x ≤ hi) ∧
      (grid ++ [0]).count 0 = 1 := by
  intro grid
  have limits (x : Nat) (hx : x ∈ grid) : 0 < x ∧ lo ≤ x ∧ x ≤ hi := by
    obtain ⟨y, _, rfl⟩ := List.mem_map.mp hx
    unfold clip
    omega
  have missing : 0 ∉ grid := fun h => Nat.lt_irrefl 0 (limits _ h).1
  exact ⟨List.length_map _, limits, by simp [List.count_eq_zero_of_not_mem missing]⟩

-- The checked dimension guard in the native planner is in bytes. The
-- extra row matters even with just one fold. Allocation can still fail.
theorem table_budget (limit count rounds folds : Nat) (hf : 0 < folds) :
    count * rounds + 1 ≤ limit / 8 / folds ↔
      (rounds * count + 1) * folds * 8 ≤ limit := by
  rw [Nat.le_div_iff_mul_le hf, Nat.le_div_iff_mul_le (by decide), Nat.mul_comm count rounds]

end AdaptiveGrid
