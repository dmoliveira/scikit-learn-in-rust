import IndicatorBlocks

namespace ColumnRecovery

open IndicatorBlocks BranchLayout

variable {A I : Type}

-- Outer none is a malformed block. Inner none is a valid block that
-- does not identify a key. A key can itself be a missing-value token.
def recover (f : Field A) (ignore : Bool) (bs : List Bool) : Option (Option A) :=
  (inverse f ignore bs).map fun key =>
    if ignore ∧ positions 0 bs = [] then none else key

theorem recovery_domain (f : Field A) (ignore : Bool) (bs : List Bool) :
    recover f ignore bs ≠ none ↔ bs.length = f.width ∧
      ((positions 0 bs).length = 1 ∨ (positions 0 bs = [] ∧ (f.dropFirst ∨ ignore))) := by
  rw [← inverse_accepts]
  simp [recover]

theorem singleton_mask (first : A) (ignore : Bool) :
    recover (fit .first [first]) ignore [] = some (if ignore then none else some first) := by
  rw [recover, singleton_inverse]
  simp [positions]

variable [DecidableEq A] {f : Field A} {ignore : Bool} {x : A}

-- With a distinct fitted vocabulary, a block is blank exactly when
-- the key has no retained column, including the zero-width case.
theorem blank_iff (distinct : f.keys.Nodup) (x : A) :
    positions 0 (f.bits x) = [] ↔ x ∉ f.visible := by
  have empty (bs : List Bool) : positions 0 bs = [] ↔ true ∉ bs := by
    rw [positions, List.map_eq_nil_iff, List.filter_eq_nil_iff]
    constructor
    · intro no hit
      obtain ⟨j, pos⟩ := List.mem_iff_getElem?.mp hit
      exact no (true, j) (List.mem_zipIdx_iff_getElem?.mpr pos) rfl
    · intro no p hp yes
      exact no (yes ▸ List.mem_of_getElem? (List.mem_zipIdx_iff_getElem?.mp hp))
  rw [empty, visible_bits f distinct]
  simp

theorem mask_rule (distinct : f.keys.Nodup) (admitted : ignore ∨ x ∈ f.keys) :
    recover f ignore (f.bits x) =
      some (if ignore ∧ x ∉ f.visible then none else some x) := by
  unfold recover
  by_cases known : x ∈ f.keys
  · simp only [known_inverse f ignore known, Option.map_some, blank_iff distinct]
  · have enabled := admitted.resolve_right known
    have hidden : x ∉ f.visible := fun h => known (List.mem_of_mem_drop h)
    rw [enabled, unknown_inverse f known]
    simp [blank_iff distinct, hidden]

def Alternative (f : Field A) (ignore : Bool) (x : A) :=
  ∃ y, (ignore ∨ y ∈ f.keys) ∧ f.bits y = f.bits x ∧ y ≠ x

-- This characterization also covers a closed universe. For example,
-- with exactly one possible unseen key and no drop, a blank identifies
-- that key in principle even though the encoder does not know its name.
theorem alternative_iff (distinct : f.keys.Nodup) (admitted : ignore ∨ x ∈ f.keys) :
    Alternative f ignore x ↔
      ignore ∧ x ∉ f.visible ∧ ∃ y, y ∉ f.visible ∧ y ≠ x := by
  constructor
  · rintro ⟨y, ok, equal, ne⟩
    obtain ⟨hy, hx⟩ := ((block_collision f distinct y x).mp equal).resolve_left ne
    refine ⟨?_, hx, y, hy, ne⟩
    by_cases enabled : ignore
    · exact enabled
    · have h := known_inverse f ignore (ok.resolve_left enabled)
      rw [equal, known_inverse f ignore (admitted.resolve_left enabled)] at h
      exact (ne (Option.some.inj (Option.some.inj h.symm))).elim
  · rintro ⟨enabled, hx, y, hy, ne⟩
    exact ⟨y, Or.inl enabled, (block_collision f distinct y x).mpr (.inr ⟨hy, hx⟩), ne⟩

-- Enough freedom to change any hidden input. Only the completeness
-- direction (a missing answer has another explanation) needs this.
def OpenKeys (f : Field A) := ∃ a b, a ∉ f.keys ∧ b ∉ f.keys ∧ a ≠ b

theorem missing_iff (distinct : f.keys.Nodup) (admitted : ignore ∨ x ∈ f.keys)
    (room : OpenKeys f) :
    recover f ignore (f.bits x) = some none ↔ Alternative f ignore x := by
  rw [mask_rule distinct admitted, alternative_iff distinct admitted]
  have spare : ∃ y, y ∉ f.visible ∧ y ≠ x := by
    obtain ⟨a, b, ha, hb, diff⟩ := room
    by_cases eq : a = x
    · exact ⟨b, fun h => hb (List.mem_of_mem_drop h), eq ▸ Ne.symm diff⟩
    · exact ⟨a, fun h => ha (List.mem_of_mem_drop h), eq⟩
  simp [spare]

variable {fs : I → Field A} {ids : List I} {input : I → A} {z : List Bool} {j : Nat} {i : I}

private theorem accepted (success : encode fs input ignore ids = some z) (hi : i ∈ ids) :
    ignore ∨ input i ∈ (fs i).keys :=
  ((checked_row _ _ _ _ _).mp success).1.imp_right fun h => h i hi

private theorem local_block (success : encode fs input ignore ids = some z) (hit : ids[j]? = some i) :
    portion (sizes fs ids) j z = (fs i).bits (input i) := by
  rw [((checked_row _ _ _ _ _).mp success).2]
  apply fitted_slice (data_widths _ _ _)
  simp [blocks, hit]

def read (fs : I → Field A) (ids : List I) (ignore : Bool) (i : I) (j : Nat) (z : List Bool) :=
  recover (fs i) ignore (portion (sizes fs ids) j z)

theorem partial_slice (success : encode fs input ignore ids = some z) (hit : ids[j]? = some i)
    (distinct : (fs i).keys.Nodup) :
    read fs ids ignore i j z =
      some (if ignore ∧ input i ∉ (fs i).visible then none else some (input i)) := by
  rw [read, local_block success hit, mask_rule distinct (accepted success (List.mem_of_getElem? hit))]

-- Sound even if no unknown key exists, or a key is itself a null token.
theorem recovered_value (success : encode fs input ignore ids = some z) (hit : ids[j]? = some i)
    (distinct : (fs i).keys.Nodup) {v : A}
    (found : read fs ids ignore i j z = some (some v)) : input i = v := by
  rw [partial_slice success hit distinct] at found
  split at found
  · cases found
  · exact Option.some.inj (Option.some.inj found)

-- The field slice identifies the same value after extracting the whole
-- branch from a larger concatenation, even across other empty branches.
theorem nested_read {ws : List Nat} {branches : Blocks Bool} {b : Nat}
    (layout : widths branches = ws) (atBranch : branches[b]? = some z)
    (success : encode fs input ignore ids = some z) (hit : ids[j]? = some i)
    (distinct : (fs i).keys.Nodup) :
    read fs ids ignore i j (portion ws b branches.flatten) =
      some (if ignore ∧ input i ∉ (fs i).visible then none else some (input i)) := by
  rw [fitted_slice layout atBranch, partial_slice success hit distinct]

section Sources
variable [DecidableEq I]

-- All fields use the same fixed schema, independently of the values in
-- the other fields. An alternative at one site extends to an entire row.
theorem alternate_row (success : encode fs input ignore ids = some z) (hit : ids[j]? = some i) :
    (∃ other, encode fs other ignore ids = some z ∧ other i ≠ input i) ↔
      Alternative (fs i) ignore (input i) := by
  constructor
  · rintro ⟨other, ok, ne⟩
    exact ⟨other i, accepted ok (List.mem_of_getElem? hit),
      (local_block ok hit).symm.trans (local_block success hit), ne⟩
  · rintro ⟨y, allowed, same, ne⟩
    let other := fun k => if k = i then y else input k
    refine ⟨other, (checked_row _ _ _ _ _).mpr ⟨?_, ?_⟩, by simpa [other]⟩
    · by_cases enabled : ignore
      · exact Or.inl enabled
      · right
        intro k hk
        by_cases key : k = i
        · subst k; simpa [other] using allowed.resolve_left enabled
        · simpa [other, key] using (accepted success hk).resolve_left enabled
    · rw [((checked_row _ _ _ _ _).mp success).2]
      apply congrArg List.flatten
      apply List.map_congr_left
      intro k _
      by_cases key : k = i
      · subst k; simpa [other] using same.symm
      · simp [other, key]

theorem missing_witness (success : encode fs input ignore ids = some z) (hit : ids[j]? = some i)
    (distinct : (fs i).keys.Nodup) (room : OpenKeys (fs i)) :
    read fs ids ignore i j z = some none ↔
      ∃ other, encode fs other ignore ids = some z ∧ other i ≠ input i := by
  rw [alternate_row success hit, read, local_block success hit,
    missing_iff distinct (accepted success (List.mem_of_getElem? hit)) room]

theorem forced_key (success : encode fs input ignore ids = some z) (hit : ids[j]? = some i)
    (distinct : (fs i).keys.Nodup) (room : OpenKeys (fs i)) (v : A) :
    read fs ids ignore i j z = some (some v) ↔
      ∀ other, encode fs other ignore ids = some z → other i = v := by
  constructor
  · exact fun found _ ok => recovered_value ok hit distinct found
  · intro forced
    have eq := forced input success
    have no : read fs ids ignore i j z ≠ some none := by
      intro missing
      obtain ⟨other, ok, diff⟩ := (missing_witness success hit distinct room).mp missing
      exact diff ((forced other ok).trans eq.symm)
    rw [partial_slice success hit distinct] at no ⊢
    split <;> simp_all

-- The composition also checks provenance. Count the input positions of
-- non-dropped branches, including duplicates within a single selector.
def uses (sources : List (List I)) (i : I) := (sources.map (List.count i)).sum

theorem unique_source (sources : List (List I)) (i : I) :
    uses sources i = 1 ↔
      ∃ before after, sources.flatten = before ++ i :: after ∧ i ∉ before ∧ i ∉ after := by
  rw [uses, ← List.count_flatten]
  constructor
  · intro single
    obtain ⟨a, b, eq⟩ := List.mem_iff_append.mp (List.count_pos_iff.mp (by omega : 0 < sources.flatten.count i))
    rw [eq, List.count_append, List.count_cons_self] at single
    exact ⟨a, b, eq, List.count_eq_zero.mp (by omega), List.count_eq_zero.mp (by omega)⟩
  · rintro ⟨a, b, eq, ha, hb⟩
    rw [eq, List.count_append, List.count_cons_self, List.count_eq_zero.mpr ha,
      List.count_eq_zero.mpr hb]

end Sources

-- The sparse decoder keeps a cursor between successive positive entries.
-- It skips every field whose exclusive end is at or before the column.
def scan (ends : List Nat) (col : Nat) := (ends.takeWhile (fun n => decide (n ≤ col))).length

theorem resume_scan (ends : List Nat) (col past : Nat) (safe : past ≤ scan ends col) :
    past + scan (ends.drop past) col = scan ends col := by
  induction ends generalizing past with
  | nil => simp [scan] at safe ⊢; exact safe
  | cons n ends ih =>
    cases past with
    | zero => simp
    | succ past =>
      have le : n ≤ col := by
        apply Decidable.byContradiction
        intro h
        simp [scan, h] at safe
      have step : scan (n :: ends) col = scan ends col + 1 := by
        simp [scan, le]
      rw [step] at safe ⊢
      rw [List.drop_succ_cons]
      have := ih past (by omega)
      omega

theorem ordered_scan (ends : List Nat) {prev col : Nat} (order : prev ≤ col) :
    scan ends prev + scan (ends.drop (scan ends prev)) col = scan ends col := by
  apply resume_scan
  induction ends with
  | nil => simp [scan]
  | cons endCol rest ih =>
    by_cases inside : endCol ≤ prev
    · simpa [scan, List.takeWhile_cons, inside, Nat.le_trans inside order] using ih
    · simp [scan, List.takeWhile_cons, inside]

private theorem scan_owner (ws : List Nat) (col : Nat) :
    scan (Sampling.offsets 0 ws).tail col = Sampling.block 0 col ws := by
  cases ws <;> simp [scan, Sampling.block, Sampling.offsets]

-- Even if several fields have equal ends, the cursor and the local
-- address of an emitted entry recover its source field and original key.
theorem sparse_key (hit : ids[j]? = some i) {k : Nat} (active : (fs i).active x = some k) :
    let ws := sizes fs ids
    let col := start ws j + k
    let owner := scan (Sampling.offsets 0 ws).tail col
    owner = j ∧ (fs i).visible[col - start ws owner]? = some x := by
  intro ws col owner
  obtain ⟨hk, key⟩ := active_key active
  have width : ws[j]? = some (fs i).width := by simp [ws, sizes, hit]
  have range : start ws j ≤ col ∧ col < start ws (j + 1) := by
    simp only [start, List.take_add_one, width, List.sum_append, col]
    simp [hk]
  have total := congrArg List.sum (List.take_append_drop (j+1) ws)
  rw [List.sum_append] at total
  have bound : col < ws.sum := by unfold start at range; omega
  have correct : owner = j := by
    rw [show owner = Sampling.block 0 col ws from scan_owner ws col]
    exact ((unique_owner ws col bound).2.2.2 j range.1 range.2).symm
  exact ⟨correct, by rw [correct]; simpa [col] using key⟩

end ColumnRecovery
