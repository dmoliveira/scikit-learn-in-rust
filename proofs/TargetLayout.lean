import TargetCells

namespace TargetLayout

open TargetCells TargetTable WindowGrid

-- The saved multiclass model contains no row order, targets, fold IDs
-- or smoothing parameter. Model the decoded fields before reading them.
structure Model where
  axis : List Nat
  means : List Rat
  keys : List (List Nat)
  tables : List (Saved Rat)

def fitted (p : Plan) (fs : List Field) : Model :=
  ⟨p.axis, prior p, fs.map Field.keys, fs.map (snapshot p)⟩

def aligned (m : Model) :=
  !m.axis.isEmpty && DeclaredKeys.increasing m.axis && m.means.length == m.axis.length &&
  !m.keys.isEmpty && m.keys.length == m.tables.length &&
  (m.keys.zip m.tables).all fun pair => check pair.1 m.axis.length pair.2

variable {p : Plan} {fs : List Field} {f : Field} {m : Model}
  {n i j k c w d x label : Nat}

theorem fitted_axes (axis : p.axis ≠ []) (sorted : p.axis.Pairwise (· < ·))
    (features : fs ≠ []) (valid : ∀ f ∈ fs, Valid p f ∧ f.keys ≠ []) :
    aligned (fitted p fs) := by
  have full (f : Field) (hf : f ∈ fs) := snapshot_shape (valid f hf).1 (valid f hf).2 axis
  simp [aligned, fitted, List.zip_map', List.all_eq_true, DeclaredKeys.adjacent_check,
    axis, sorted, features, prior]
  exact full

-- Checking just a zip could silently skip a trailing field. Both
-- vectors must have the fitted length before the paired checks suffice.
theorem field_at (accepted : aligned m) (pos : j < m.keys.length) :
    ∃ keys s, m.keys[j]? = some keys ∧ m.tables[j]? = some s ∧
      check keys m.axis.length s ∧ m.means.length = m.axis.length := by
  simp only [aligned, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at accepted
  obtain ⟨⟨⟨⟨_, means⟩, _⟩, size⟩, valid⟩ := accepted
  have inside : j < m.tables.length := by omega
  have both : j < (m.keys.zip m.tables).length := by rw [List.length_zip]; omega
  refine ⟨_, _, List.getElem?_eq_getElem pos, List.getElem?_eq_getElem inside, ?_, means⟩
  simpa only [List.getElem_zip] using valid _ (List.getElem_mem both)

def read (m : Model) (j x c : Nat) : Option Rat := do
  let keys ← m.keys[j]?
  let s ← m.tables[j]?
  query keys s m.means x c

theorem valid_read (accepted : aligned m) (pos : j < m.keys.length)
    (col : c < m.axis.length) (x : Nat) : ∃ a, read m j x c = some a := by
  obtain ⟨keys, s, hk, hs, ok, width⟩ := field_at accepted pos
  have sorted := ((checked_shape _ _ _).mp ok).2.1
  simp only [read, hk, hs]
  change ∃ a, query keys s m.means x c = some a
  by_cases known : x ∈ keys
  · obtain ⟨k, hit⟩ := List.mem_iff_getElem?.mp known
    obtain ⟨a, _, eq⟩ := column_at ok (List.getElem?_eq_some_iff.mp hit).choose col
    exact ⟨a, (query_hit sorted hit _ _ _).trans eq⟩
  · rw [query_miss sorted known]
    exact ⟨_, List.getElem?_eq_getElem (by omega)⟩

theorem fitted_read (hit : fs[j]? = some f) (ok : Valid p f)
    (atClass : p.axis[c]? = some label) (x : Nat) :
    read (fitted p fs) j x c = some (refit p f (List.range p.n) x label) := by
  simpa [read, fitted, hit] using full_lookup ok atClass x

-- Training checks the width against the remaining budget after dividing
-- by bytes, features and rows. Inference knows the input cell count.
theorem design_budget (limit : Nat) (rows : 0 < n) (fields : 0 < d) :
    (w ≤ limit / 8 / d / n ↔ n * (d*w) * 8 ≤ limit) ∧
    (w ≤ limit / 8 / (n*d) ↔ n * (d*w) * 8 ≤ limit) := by
  rw [Nat.le_div_iff_mul_le rows, Nat.le_div_iff_mul_le fields,
    Nat.le_div_iff_mul_le (Nat.mul_pos rows fields)]
  simp [Nat.le_div_iff_mul_le (by decide : 0 < 8), Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]

-- The physical row and column strides are exchanged between the two
-- output buffers. Both offsets have the same unique logical owner.
theorem physical_offsets (row : i < n) (feature : j < d) (col : c < w) :
    let slot := j*w+c
    (slot*n+i < d*w*n ∧ i*(d*w)+slot < n*(d*w)) ∧
    ∀ a b e, a < n → b < d → e < w →
      (((b*w+e)*n+a = slot*n+i ∨ a*(d*w)+(b*w+e) = i*(d*w)+slot) ↔
        a = i ∧ b = j ∧ e = c) := by
  intro slot
  obtain ⟨within, which⟩ := CrossFit.member_column _ _ _ _ feature col
  obtain ⟨train, byCol⟩ := CrossFit.member_column _ _ _ _ within row
  obtain ⟨infer, byRow⟩ := CrossFit.member_column _ _ _ _ row within
  refine ⟨⟨train, infer⟩, ?_⟩
  intro a b e ha hb he
  rw [byCol _ _ ha, byRow _ _ (address hb he).1, which _ _ he]
  exact ⟨Or.rec (fun h => ⟨h.2, h.1⟩) id, Or.inr⟩

-- Flatten first by feature, then class, then sample. Reversing the
-- matrix axes is a view: its physical offset still has sample stride 1.
def train (p : Plan) (fs : List Field) :=
  fs.flatMap fun f => emit p.axis.length p.n fun c i =>
    p.axis[c]?.bind (held p f i)

def predict (m : Model) (n : Nat) (q : Nat → Nat → Nat) :=
  (List.range n).flatMap fun i => emit m.keys.length m.axis.length fun j c =>
    read m j (q i j) c

theorem output_sizes (p : Plan) (fs : List Field) (m : Model) (n : Nat) (q : Nat → Nat → Nat) :
    (train p fs).length = fs.length * p.axis.length * p.n ∧
    (predict m n q).length = n * (m.keys.length * m.axis.length) := by
  simp [train, predict, List.length_flatMap, block_size, List.map_const',
    List.sum_replicate_nat, Nat.mul_assoc]

theorem training_cell (hit : fs[j]? = some f) (atClass : p.axis[c]? = some label)
    (row : i < p.n) :
    (train p fs)[(j*p.axis.length+c)*p.n+i]? = some (held p f i label) := by
  have col := (List.getElem?_eq_some_iff.mp atClass).choose
  rw [train, Nat.add_mul, Nat.mul_assoc, Nat.add_assoc,
    in_block _ (fun _ => block_size ..) hit (address col row).1, block_cell col row, atClass]
  rfl

theorem query_cell (row : i < n) (feature : j < m.keys.length)
    (col : c < m.axis.length) (q : Nat → Nat → Nat) :
    (predict m n q)[i*(m.keys.length*m.axis.length)+(j*m.axis.length+c)]? =
      some (read m j (q i j) c) := by
  rw [predict, in_block _ (fun _ => block_size ..) (List.getElem?_range row) (address feature col).1,
    block_cell feature col]

-- Before string formatting a name is a pair of feature and class
-- identities. Distinct pairs need not have distinct printed strings.
def names (m : Model) (name : Nat → Nat) :=
  (List.range m.keys.length).flatMap fun j => m.axis.map (name j, ·)

def reports (m : Model) := ClassColumns.flat m.axis.length (m.tables.map column)

theorem name_at (pos : j < m.keys.length) (atClass : m.axis[c]? = some label)
    (name : Nat → Nat) : (names m name)[j*m.axis.length+c]? = some (name j, label) := by
  rw [names, in_block _ (fun _ => List.length_map _) (List.getElem?_range pos)
    (List.getElem?_eq_some_iff.mp atClass).choose, List.getElem?_map, atClass]
  rfl

theorem report_at {s : Saved Rat} (hit : m.tables[j]? = some s) (col : c < m.axis.length) :
    (reports m).length = m.tables.length * m.axis.length ∧
    (reports m)[j*m.axis.length+c]? = some (column s c) := by
  simpa only [reports, List.length_map] using
    ClassColumns.flat_member m.axis.length (m.tables.map column) j c (column s) (by simp [hit]) col

theorem report_value (hit : fs[j]? = some f) (ok : Valid p f)
    (atClass : p.axis[c]? = some label) (atKey : f.keys[k]? = some x) :
    let slot := j*p.axis.length+c
    ((reports (fitted p fs))[slot]?.bind (·[k]?)) =
      some (some (refit p f (List.range p.n) x label)) := by
  have table : (fitted p fs).tables[j]? = some (snapshot p f) := by simp [fitted, hit]
  have col := (List.getElem?_eq_some_iff.mp atClass).choose
  have row := (List.getElem?_eq_some_iff.mp atKey).choose
  have checked := snapshot_shape ok (List.ne_nil_of_mem (List.mem_of_getElem? atKey))
    (List.ne_nil_of_mem (List.mem_of_getElem? atClass))
  obtain ⟨a, printed, stored⟩ := column_at checked row col
  have result := full_lookup ok atClass x
  rw [query_hit ok.sorted atKey, stored] at result
  intro slot
  have report : (reports (fitted p fs))[slot]? = some (column (snapshot p f) c) :=
    (report_at table col).2
  rw [report]
  exact printed.trans (congrArg some result)

theorem held_only (hit : fs[j]? = some f) (ok : Valid p f)
    (atClass : p.axis[c]? = some label) (row : i < p.n)
    (absent : ∀ a < p.n, p.fold a ≠ p.fold i → p.y a ≠ label) :
    (train p fs)[(j*p.axis.length+c)*p.n+i]? = some (some 0) := by
  rw [training_cell hit atClass row, held_zero ok row absent]

-- Compare an arbitrary held row and a future query; their targets may
-- differ, and an unseen query key has no corresponding report row.
theorem same_slot (hit : fs[j]? = some f) (ok : Valid p f)
    (atClass : p.axis[c]? = some label) (row : i < p.n) {r : Nat} (later : r < n)
    (q : Nat → Nat → Nat) (name : Nat → Nat) :
    let slot := j*p.axis.length+c
    let m := fitted p fs
    (names m name)[slot]? = some (name j, label) ∧
    (train p fs)[slot*p.n+i]? =
      some (some (refit p f (TargetEncoding.training p.fold i (List.range p.n)) (f.key i) label)) ∧
    (predict m n q)[r*(fs.length*p.axis.length)+slot]? =
      some (some (refit p f (List.range p.n) (q r j) label)) := by
  have inside := (List.getElem?_eq_some_iff.mp hit).choose
  have pos : j < (fitted p fs).keys.length := by simpa [fitted] using inside
  have col := (List.getElem?_eq_some_iff.mp atClass).choose
  intro slot m
  refine ⟨name_at pos atClass name, ?_, ?_⟩
  · rw [training_cell hit atClass row, held_refit ok row]
  · have out := query_cell later pos col q
    rw [fitted_read hit ok atClass] at out
    simpa only [m, fitted, List.length_map] using out

end TargetLayout
