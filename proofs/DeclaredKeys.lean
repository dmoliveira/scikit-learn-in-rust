import IndicatorRows
import ColumnRecovery

namespace DeclaredKeys

-- Use ranks in one exact order, including the query. The ordinal axis
-- here is its ordinary prefix; a missing marker has a separate code.
-- The shared LabelOrder stores no indices for an increasing declaration.
def increasing : List Nat → Bool
  | a :: b :: rest => decide (a < b) && increasing (b :: rest)
  | _ => true

theorem adjacent_check (keys : List Nat) :
    increasing keys ↔ keys.Pairwise (· < ·) := by
  match keys with
  | [] | [_] => simp [increasing]
  | a :: b :: rest =>
    rw [increasing, Bool.and_eq_true, decide_eq_true_eq, adjacent_check (b :: rest),
      List.pairwise_cons (a := a)]
    refine ⟨fun ⟨ab, tail⟩ => ⟨?_, tail⟩, fun h => ⟨h.1 b (by simp), h.2⟩⟩
    intro c hc
    rcases List.mem_cons.mp hc with rfl | hc
    · exact ab
    · exact Nat.lt_trans ab ((List.pairwise_cons.mp tail).1 c hc)

-- The default cannot be reached by a prepared table. The sort moves
-- positions only. Its choice of tie order will not affect acceptance.
def key (keys : List Nat) (i : Nat) := keys[i]?.getD 0
def ranks (keys : List Nat) :=
  (List.range keys.length).mergeSort (fun a b => decide (key keys a ≤ key keys b))

def prepare (keys : List Nat) : Option (List Nat) :=
  if increasing keys then some []
  else
    let ids := ranks keys
    if increasing (ids.map (key keys)) then some ids else none

def lookup (keys ids : List Nat) (x : Nat) :=
  if ids = [] then LabelIdentity.lookup keys x
  else (LabelIdentity.lookup (ids.map (key keys)) x).bind fun rank => ids[rank]?

variable {keys ids : List Nat}

theorem rank_layout (keys : List Nat) :
    (ranks keys).Perm (List.range keys.length) ∧
      ((ranks keys).map (key keys)).Pairwise (· ≤ ·) := by
  refine ⟨List.mergeSort_perm _ _, ?_⟩
  rw [List.pairwise_map]
  simpa [ranks] using List.pairwise_mergeSort
    (le := fun a b => decide (key keys a ≤ key keys b))
    (by simp; intros; omega) (by simp; intros; omega) (List.range keys.length)

-- Supply the alignment premise of the abstract declared-column lemma
-- from the physical permutation. No second array of keys is required.
def entries (keys ids : List Nat) := ids.map (fun i => (key keys i, i))

theorem rank_entries (perm : ids.Perm (List.range keys.length)) :
    (entries keys ids).Perm keys.zipIdx := by
  have identity : entries keys (List.range keys.length) = keys.zipIdx := by
    rw [entries, List.range_eq_range', ← List.zipIdx_map_snd 0 keys, List.map_map]
    refine Eq.trans ?_ (List.map_id keys.zipIdx)
    apply List.map_congr_left
    intro p hp
    simp [key, List.mem_zipIdx_iff_getElem?.mp hp]
  rw [← identity]
  exact perm.map _

theorem rank_check (keys : List Nat) :
    increasing ((ranks keys).map (key keys)) ↔ keys.Nodup := by
  obtain ⟨perm, sorted⟩ := rank_layout keys
  have labels : (entries keys (ranks keys)).map Prod.fst = (ranks keys).map (key keys) := by
    simp [entries, Function.comp_def]
  rw [adjacent_check, ← labels]
  exact IndicatorRows.declaration_check (rank_entries perm) (labels.symm ▸ sorted)

theorem accepted (keys : List Nat) : prepare keys ≠ none ↔ keys.Nodup := by
  by_cases sorted : increasing keys
  · simp [prepare, sorted, show keys.Nodup from (adjacent_check keys |>.mp sorted).imp Nat.ne_of_lt]
  · simp [prepare, sorted, rank_check]

theorem no_indices (keys : List Nat) : prepare keys = some [] ↔ keys.Pairwise (· < ·) := by
  by_cases sorted : increasing keys
  · simp [prepare, sorted, ← adjacent_check]
  · have nonempty : ranks keys ≠ [] := by
      intro empty
      have zero := (rank_layout keys).1.length_eq
      rw [empty, List.length_nil, List.length_range] at zero
      simp [List.eq_nil_of_length_eq_zero zero.symm, increasing] at sorted
    simp [prepare, sorted, nonempty, ← adjacent_check]

theorem index_bounds (ok : prepare keys = some ids) (i : Nat) (hi : i ∈ ids) :
    i < keys.length := by
  unfold prepare at ok
  split at ok
  · simp_all
  · dsimp only at ok
    split at ok
    · cases ok
      exact List.mem_range.mp ((rank_layout keys).1.mem_iff.mp hi)
    · contradiction

-- Any sorted permutation suffices, not just the reference sort above.
theorem indirect_lookup (perm : ids.Perm (List.range keys.length))
    (strict : increasing (ids.map (key keys))) (x : Nat) :
    (LabelIdentity.lookup (ids.map (key keys)) x).bind (fun rank => ids[rank]?) =
      keys.idxOf? x := by
  have ordered : ((entries keys ids).map Prod.fst).Pairwise (· < ·) := by
    simpa [entries, Function.comp_def] using (adjacent_check _).mp strict
  simpa [IndicatorRows.column, entries, Function.comp_def] using
    IndicatorRows.declared_column (rank_entries perm) ordered x

theorem prepared_lookup (ok : prepare keys = some ids) (x : Nat) :
    lookup keys ids x = keys.idxOf? x := by
  by_cases empty : ids = []
  · subst ids
    exact LabelIdentity.checked_lookup ((no_indices keys).mp ok) x
  rw [lookup, ite_eq_right empty]
  unfold prepare at ok
  split at ok
  · simp_all
  · dsimp only at ok
    split at ok
    next strict =>
      cases ok
      exact indirect_lookup (rank_layout keys).1 strict x
    · contradiction

theorem lookup_at (ok : prepare keys = some ids) (x i : Nat) :
    lookup keys ids x = some i ↔ keys[i]? = some x := by
  rw [prepared_lookup ok]
  exact IndicatorRows.position ((accepted _).mp (by simp [ok])) x i

-- Agreement only on the training rows is insufficient. At fixed width
-- *every* change of identity has a witness among the declared keys.
variable {other order : List Nat}

theorem retained_lookup (old : prepare keys = some ids) (new : prepare other = some order) :
    (∀ x ∈ keys, lookup other order x = lookup keys ids x) ↔
      ∃ extra, other = keys ++ extra := by
  rw [← Baselines.declared_code_stability]
  constructor
  · intro agree i hi
    have hit := List.getElem?_eq_getElem hi
    rw [hit, ← lookup_at new, agree _ (List.getElem_mem hi), lookup_at old, hit]
  · intro agree x hx
    obtain ⟨i, hit⟩ := List.mem_iff_getElem?.mp hx
    rw [(lookup_at old x i).mpr hit, lookup_at new,
      agree i (List.getElem?_eq_some_iff.mp hit).choose, hit]

theorem changed_key (old : prepare keys = some ids) (new : prepare other = some order)
    (width : other.length = keys.length) :
    (∃ x ∈ keys, lookup other order x ≠ lookup keys ids x) ↔ other ≠ keys := by
  constructor
  · rintro ⟨x, _, different⟩ rfl
    exact different ((prepared_lookup new x).trans (prepared_lookup old x).symm)
  · intro different
    apply Classical.byContradiction
    intro no
    have agree : ∀ x ∈ keys, lookup other order x = lookup keys ids x :=
      fun x hx => Classical.byContradiction fun ne => no ⟨x, hx, ne⟩
    obtain ⟨extra, rfl⟩ := (retained_lookup old new).mp agree
    simp at width
    exact different (by simp [width])

open IndicatorBlocks

-- One query has two outputs: a local indicator address and a flag.
-- `none` alone cannot say whether the category was known but dropped.
def probe (f : Field Nat) (ids : List Nat) (x : Nat) : Option Nat × Bool :=
  match lookup f.keys ids x with
  | none => (none, true)
  | some k => (if f.skip ≤ k then some (k - f.skip) else none, false)

variable {f : Field Nat}

theorem probe_result (ok : prepare f.keys = some ids) (x : Nat) :
    probe f ids x = (f.active x, decide (x ∉ f.keys)) := by
  rw [probe, prepared_lookup ok, Field.active]
  cases hit : f.keys.idxOf? x with
  | none => simp [List.idxOf?_eq_none_iff.mp hit]
  | some i =>
    obtain ⟨hi, eq, _⟩ := List.idxOf?_eq_some_iff.mp hit
    simp [show x ∈ f.keys from eq ▸ List.getElem_mem hi]

theorem retained_level (ok : prepare f.keys = some ids) (x j : Nat) :
    (probe f ids x).1 = some j ↔ f.visible[j]? = some x := by
  rw [probe_result ok, active_at, ← prepared_lookup ok, lookup_at ok,
    Field.visible, List.getElem?_drop]

-- Collect a single field's warning bit over a batch. A physical row
-- number addresses its input in `x`. Repeated visits do not count twice.
def reported (f : Field Nat) (ids rows : List Nat) (x : Nat → Nat) :=
  rows.any fun i => (probe f ids (x i)).2

theorem reported_iff (ok : prepare f.keys = some ids) (rows : List Nat) (x : Nat → Nat) :
    reported f ids rows x ↔ ∃ i ∈ rows, x i ∉ f.keys := by
  simp [reported, List.any_eq_true, probe_result ok]

-- What could a caller learn even if the field warning was retained
-- alongside all the indicators? Ask whether *membership*, rather than
-- the value of an unknown key, can still vary at the chosen row.
def Ambiguous (f : Field Nat) (ids rows : List Nat) (x : Nat → Nat) (i : Nat) :=
  ∃ y : Nat → Nat, (∀ k ∈ rows, f.bits (x k) = f.bits (y k)) ∧
    reported f ids rows x = reported f ids rows y ∧ (x i ∈ f.keys ↔ y i ∉ f.keys)

private theorem dropped (distinct : f.keys.Nodup) (nonempty : f.keys ≠ []) :
    (∃ b ∈ f.keys, b ∉ f.visible) ↔ f.dropFirst := by
  obtain ⟨ks, drop⟩ := f
  cases drop <;> cases ks <;> simp [Field.visible, Field.skip] at distinct nonempty ⊢ <;> grind

private theorem hidden {x : Nat} (miss : x ∉ f.keys) : x ∉ f.visible :=
  fun h => miss (List.mem_of_mem_drop h)

-- With a dropped baseline, a warning and a single blank, that blank
-- must be the miss. Two blanks let us put the miss in either row.
theorem warning_ambiguity (ok : prepare f.keys = some ids) (nonempty : f.keys ≠ [])
    {rows : List Nat} {i : Nat} (inside : i ∈ rows) (x : Nat → Nat) :
    Ambiguous f ids rows x i ↔ f.dropFirst ∧ reported f ids rows x ∧ x i ∉ f.visible ∧
      ∃ j ∈ rows, j ≠ i ∧ x j ∉ f.visible := by
  have distinct := (accepted f.keys).mp (by simp [ok])
  constructor
  · rintro ⟨y, bits, flag, flip⟩
    have ne : x i ≠ y i := by intro eq; rw [eq] at flip; simp at flip
    obtain ⟨hx, hy⟩ := ((block_collision f distinct _ _).mp (bits i inside)).resolve_left ne
    by_cases known : x i ∈ f.keys
    · have warned : reported f ids rows x := flag.trans
        ((reported_iff ok rows y).mpr ⟨i, inside, flip.mp known⟩)
      obtain ⟨j, hj, miss⟩ := (reported_iff ok rows x).mp warned
      exact ⟨(dropped distinct nonempty).mp ⟨_, known, hx⟩, warned, hx,
        j, hj, fun eq => miss (eq.symm ▸ known), hidden miss⟩
    · have known' : y i ∈ f.keys := Classical.byContradiction fun h => known (flip.mpr h)
      have warned := (reported_iff ok rows x).mpr ⟨i, inside, known⟩
      obtain ⟨j, hj, miss⟩ := (reported_iff ok rows y).mp (flag.symm.trans warned)
      refine ⟨(dropped distinct nonempty).mp ⟨_, known', hy⟩, warned, hx,
        j, hj, fun eq => miss (eq.symm ▸ known'), ?_⟩
      rcases (block_collision f distinct _ _).mp (bits j hj) with eq | blank
      · rw [eq]; exact hidden miss
      · exact blank.1
  · rintro ⟨drop, warned, hi, j, hj, diff, blank⟩
    obtain ⟨b, known, hb⟩ := (dropped distinct nonempty).mpr drop
    obtain ⟨w, _, miss⟩ := (reported_iff ok rows x).mp warned
    let swap := if x i ∈ f.keys then x w else b
    let y := fun k => if k = i then swap else if k = j then x w else x k
    have hs : swap ∉ f.visible := by unfold swap; split <;> first | exact hidden miss | exact hb
    refine ⟨y, ?_, warned.trans ?_, ?_⟩
    · intro k _
      apply (block_collision f distinct _ _).mpr
      by_cases atI : k = i
      · subst k; exact .inr ⟨hi, by simpa [y] using hs⟩
      by_cases atJ : k = j
      · subst k; exact .inr ⟨blank, by simpa [y, diff] using hidden miss⟩
      · exact .inl (by simp [y, atI, atJ])
    · exact ((reported_iff ok rows y).mpr ⟨j, hj, by simpa [y, diff] using miss⟩).symm
    · by_cases member : x i ∈ f.keys <;> simp [y, swap, member, known, miss]

-- The multilabel adapter instead collects a *set of missed labels*.
-- This is about the exact set, before formatting a warning as text.
abbrev Batch := List (List Nat)

def Missed (keys ids : List Nat) (rows : Batch) (x : Nat) :=
  lookup keys ids x = none ∧ ∃ i, ∃ hi : i < rows.length, x ∈ rows[i]

theorem missed_iff (ok : prepare keys = some ids) (rows : Batch) (x : Nat) :
    Missed keys ids rows x ↔ x ∉ keys ∧ x ∈ rows.flatten := by
  rw [Missed, prepared_lookup ok, List.idxOf?_eq_none_iff, List.mem_flatten]
  refine and_congr_right fun _ => ⟨?_, ?_⟩
  · rintro ⟨i, hi, hit⟩
    exact ⟨_, List.getElem_mem hi, hit⟩
  · rintro ⟨row, hr, hit⟩
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hr
    exact ⟨i, hi, hit⟩

def replay (keys : List Nat) (row : List Nat) :=
  IndicatorRows.decode keys (IndicatorRows.active keys row)

private theorem replay_keys (ok : prepare keys = some ids) (row : List Nat) :
    replay keys row = keys.filter row.contains := by
  have unique := (accepted keys).mp (by simp [ok])
  have hit : [row][0]? = some row := rfl
  simpa [replay, IndicatorRows.encode, IndicatorRows.read_packed] using
    IndicatorRows.inverse_row unique hit

-- Unlike a rule quantified over all possible batches, a particular
-- batch can transfer to a larger vocabulary without losing a single bit.
theorem batch_transfer (old : prepare keys = some ids) (new : prepare other = some order)
    (rows : Batch) :
    IndicatorRows.encode other (rows.map (replay keys)) = IndicatorRows.encode other rows ↔
      ∀ x ∈ other, ¬Missed keys ids rows x := by
  have unique := (accepted other).mp (by simp [new])
  rw [IndicatorRows.encode, IndicatorRows.encode, IndicatorRows.packed_identity,
    List.map_map, List.map_inj_left]
  simp only [Function.comp_apply, IndicatorRows.same_row unique, replay_keys old,
    List.mem_filter, List.contains_iff_mem, missed_iff old, List.mem_flatten]
  constructor
  · rintro agree x hx ⟨unknown, row, hr, present⟩
    exact unknown ((agree row hr x hx).mpr present).1
  · intro safe row hr x hx
    exact ⟨And.right, fun present =>
      ⟨Classical.byContradiction fun miss => safe x hx ⟨miss, row, hr, present⟩, present⟩⟩

-- A repeated offset becomes nonempty exactly for an originally blank
-- row containing a missed key which now has a column.
theorem gains_entry (old : prepare keys = some ids) (new : prepare other = some order)
    {rows : Batch} {i : Nat} {row : List Nat} (hit : rows[i]? = some row)
    (blank : (IndicatorRows.encode keys rows).ptr[i]? =
      (IndicatorRows.encode keys rows).ptr[i+1]?) :
    (IndicatorRows.encode other rows).ptr[i]? ≠ (IndicatorRows.encode other rows).ptr[i+1]? ↔
      ∃ x ∈ row, x ∈ other ∧ Missed keys ids rows x := by
  have absent := (IndicatorRows.repeated_offset ((accepted keys).mp (by simp [old])) hit).mp blank
  rw [ne_eq, IndicatorRows.repeated_offset ((accepted other).mp (by simp [new])) hit]
  constructor
  · intro changed
    apply Classical.byContradiction
    intro no
    exact changed fun x hx known => no ⟨x, hx, known, (missed_iff old rows x).mpr
      ⟨absent x hx, List.mem_flatten.mpr ⟨_, List.mem_of_getElem? hit, hx⟩⟩⟩
  · rintro ⟨x, hx, known, _⟩ empty
    exact empty x hx known

-- Can the missed set locate a label? Move it to any nonempty choice of
-- rows, holding every other label's membership fixed.
def place (x : Nat) (pick : Nat → Bool) (rows : Batch) : Batch :=
  rows.zipIdx.map fun (row, i) => if pick i then x :: row else row.filter (· != x)

private theorem placed (x y : Nat) (pick : Nat → Bool) (rows : Batch) (i : Nat)
    (hi : i < rows.length) :
    y ∈ (place x pick rows)[i]'(by simpa [place] using hi) ↔
      if y = x then pick i = true else y ∈ rows[i] := by
  simp only [place, List.getElem_map, List.getElem_zipIdx]
  by_cases same : y = x <;> cases choice : pick i <;> simp [same, choice]

theorem relocate {rows : Batch} {x : Nat} (ok : prepare keys = some ids)
    (miss : Missed keys ids rows x) (pick : Nat → Bool)
    (somewhere : ∃ i, i < rows.length ∧ pick i) :
    IndicatorRows.encode keys (place x pick rows) = IndicatorRows.encode keys rows ∧
      ∀ y, Missed keys ids (place x pick rows) y ↔ Missed keys ids rows y := by
  have length : (place x pick rows).length = rows.length := by simp [place]
  have unknown := ((missed_iff ok rows x).mp miss).1
  constructor
  · rw [IndicatorRows.same_batch ((accepted keys).mp (by simp [ok]))]
    refine ⟨length, fun i _ hi y hy => ?_⟩
    have ne : y ≠ x := fun h => unknown (h ▸ hy)
    simpa [ne] using placed x y pick rows i hi
  · intro y
    by_cases same : y = x
    · subst y
      obtain ⟨i, hi, yes⟩ := somewhere
      exact iff_of_true ⟨miss.1, i, by omega, (placed x x pick rows i hi).mpr (by simp [yes])⟩ miss
    · unfold Missed
      refine and_congr_right fun _ => ⟨?_, ?_⟩
      · rintro ⟨i, hi, present⟩
        have h : i < rows.length := by omega
        exact ⟨i, h, by simpa [same] using (placed x y pick rows i h).mp present⟩
      · rintro ⟨i, hi, present⟩
        exact ⟨i, by omega, (placed x y pick rows i hi).mpr (by simp [same, present])⟩

theorem new_column (new : prepare other = some order) {x j : Nat} (hit : other[j]? = some x)
    (pick : Nat → Bool) (rows : Batch) (i : Nat) (hi : i < rows.length) :
    ∃ cols, IndicatorRows.read (IndicatorRows.encode other (place x pick rows)) i = some cols ∧
      (j ∈ cols ↔ pick i) := by
  have inside : i < (place x pick rows).length := by simpa [place] using hi
  obtain ⟨cols, read, _, mem⟩ := IndicatorRows.row_columns
    ((accepted other).mp (by simp [new])) (List.getElem?_eq_getElem inside)
  refine ⟨cols, read, ?_⟩
  rw [mem, hit]
  simpa using placed x x pick rows i hi

end DeclaredKeys
