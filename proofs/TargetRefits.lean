import TargetSplits
import TargetLayout

namespace TargetRefits

open CrossFit TargetSplits TargetEncoding

variable {p : Nat → Fold} {n k i f j c label : Nat} {d : Nat → Nat} {order : List Nat}

-- A supplying splitter can reverse the training indices. The native
-- reductions follow their own fold/row order, using exactly that set.
theorem training_rows (done : assign n p k = some d) (hf : f < k) (test : i ∈ (p f).test)
    (rows : order.Perm (List.range n)) :
    (training d i order).Perm (p f).train := by
  have both := ((assigned ..).mp done).1.2.1 f hf
  have unique := (List.nodup_append.mp (both.2.2.symm.nodup List.nodup_range)).1
  have eq := ((membership done hf i).1.mp test).2
  unfold training
  apply (List.perm_ext_iff_of_nodup ((rows.symm.nodup List.nodup_range).filter _) unique).mpr
  intro a
  rw [List.mem_filter, rows.mem_iff, List.mem_range, bne_iff_ne, eq, (membership done hf a).2]

theorem category_rows (done : assign n p k = some d) (hf : f < k) (test : i ∈ (p f).test)
    (rows : order.Perm (List.range n)) (key : Nat → Nat) :
    (training d i (order.filter fun a => key a == key i)).Perm
      ((p f).train.filter fun a => key a == key i) := by
  have commute : training d i (order.filter fun a => key a == key i) =
      (training d i order).filter (fun a => key a == key i) := by
    simp [training, Bool.and_comm]
  rw [commute]
  exact (training_rows done hf test rows).filter _

section FixedOrder

variable {S Y V : Type} (r : Reducer Y S)

-- No arithmetic hypotheses. Changing the entire held fold leaves the
-- callback unchanged, even for an order-sensitive rounded reduction.
theorem prior_summary (done : assign n p k = some d) (hf : f < k) (test : i ∈ (p f).test)
    (rows : order.Perm (List.range n)) (sorted : Sorted d order)
    (y z : Nat → Y) (same : ∀ a ∈ (p f).train, y a = z a) :
    ∃ s, callback r (runs d order) y f = some s ∧ callback r (runs d order) z f = some s ∧
      s.n = (p f).train.length ∧ 0 < s.n := by
  obtain ⟨hi, eq⟩ := (membership done hf i).1.mp test
  obtain ⟨s, a, b, len⟩ := training_summary r d i order sorted
    (rows.mem_iff.mpr (List.mem_range.mpr hi)) y z fun t ht ne =>
      same t ((membership done hf t).2.mpr
        ⟨List.mem_range.mp (rows.subset ht), eq ▸ ne⟩)
  rw [eq] at a b
  rw [(training_rows done hf test rows).length_eq] at len
  have populated := (((assigned ..).mp done).1.2.1 f hf).1
  exact ⟨s, a, b, len, len ▸ List.length_pos_iff.mpr populated⟩

theorem explicit_isolation (done : assign n p k = some d) (hf : f < k) (test : i ∈ (p f).test)
    (rows : order.Perm (List.range n)) (sorted : Sorted d order)
    (y z : Nat → Y) (same : ∀ a ∈ (p f).train, y a = z a)
    (key : Nat → Nat) (known : Bool) (mean : Summary S → V) (estimate : Summary S → Summary S → V) :
    ∃ value, encode r d key i order y known mean estimate = some value ∧
      encode r d key i order z known mean estimate = some value := by
  obtain ⟨hi, eq⟩ := (membership done hf i).1.mp test
  exact target_isolation r d key i order sorted (rows.mem_iff.mpr (List.mem_range.mpr hi))
    y z (fun a ha ne => same a ((membership done hf a).2.mpr
      ⟨List.mem_range.mp (rows.subset ha), eq ▸ ne⟩)) known mean estimate

end FixedOrder

-- In rational arithmetic we can also change summation order. Both
-- inputs to smoothing come from the literal training list, including
-- when an entire category vanishes or its key was undeclared.
theorem explicit_refit (done : assign n p k = some d) (hf : f < k) (test : i ∈ (p f).test)
    (rows : order.Perm (List.range n)) (sorted : Sorted d order)
    (key : Nat → Nat) (y : Nat → Rat) (known : Bool)
    (estimate : Summary (Rat × Rat) → Summary (Rat × Rat) → Rat) :
    let group := (p f).train.filter fun a => key a == key i
    let prior := moments ((p f).train.map y)
    encode exactStats d key i order y known (fun s => s.data.1) estimate =
      some (if known && group.length != 0 then estimate (moments (group.map y)) prior
            else prior.data.1) := by
  have hi := ((membership done hf i).1.mp test).1
  have train := training_rows done hf test (List.Perm.refl (List.range n))
  have peers := train.filter fun a => key a == key i
  unfold training at train peers
  rw [encoding_refit _ _ _ _ _ sorted rows hi, perm_moments (train.map y),
    perm_moments (peers.map y), peers.length_eq]

open TargetCells TargetBlock

variable {model : Plan} {field : Field} {fields : List Field}

theorem explicit_class (done : assign model.n p k = some model.fold)
    (hf : f < k) (test : i ∈ (p f).test) (ok : Valid model field) (label : Nat) :
    held model field i label =
      some (refit model field (p f).train (field.key i) label) := by
  rw [held_callback ok, explicit_refit done hf test ok.allRows (prior_order ok)]
  simp only [refit, peers, Bool.and_eq_true, decide_eq_true_eq, bne_iff_ne, ne_eq,
    List.length_eq_zero_iff, fitted, List.map_map]
  split
  · rfl
  · rw [← List.map_map, bit_mean]

theorem explicit_cell (done : assign model.n p k = some model.fold)
    (hf : f < k) (test : i ∈ (p f).test) (hit : fields[j]? = some field)
    (ok : Valid model field) (col : model.axis[c]? = some label) :
    (TargetLayout.train model fields)[(j*model.axis.length+c)*model.n+i]? =
      some (some (refit model field (p f).train (field.key i) label)) := by
  rw [TargetLayout.training_cell hit col (((membership done hf i).1.mp test).1),
    explicit_class done hf test ok]

theorem missing_label (done : assign model.n p k = some model.fold)
    (hf : f < k) (test : i ∈ (p f).test) (hit : fields[j]? = some field)
    (ok : Valid model field) (col : model.axis[c]? = some label)
    (missing : label ∉ (p f).train.map model.y) :
    (TargetLayout.train model fields)[(j*model.axis.length+c)*model.n+i]? =
      some (some 0) := by
  rw [explicit_cell done hf test hit ok col, absent_class _ _ _ _ missing]

-- Begin at the untrusted generator. The last resume may erase both
-- arrays. The cell uses the training indices at the *first* yield and
-- the row membership at the *second* yield, not either final view.
theorem yielded_cell {S : Type} {ps : List (SplitSnapshots.Pair S)} {s : S}
    {r : SplitSnapshots.Pair S} {finish : S → S} {fs : List Fold}
    (atPair : ps[f]? = some r)
    (sides : SplitSnapshots.prepare (SplitSnapshots.checked model.n)
      (SplitSnapshots.snapshot (fun _ => false) finish ps s).1 = some fs)
    (done : assign model.n (atFold fs) fs.length = some model.fold)
    (hit : fields[j]? = some field) (ok : Valid model field) (col : model.axis[c]? = some label) :
    let q := SplitSnapshots.decode (SplitSnapshots.yielded
      ((ps.take f).foldl SplitSnapshots.after s) r)
    i ∈ q.test → (TargetLayout.train model fields)[(j*model.axis.length+c)*model.n+i]? =
      some (some (refit model field q.train (field.key i) label)) := by
  intro q test
  obtain ⟨size, pair⟩ := SplitSnapshots.owned_fold (by simp [SplitSnapshots.Stable]) atPair sides
  have hf : f < fs.length := size ▸ (List.getElem?_eq_some_iff.mp atPair).choose
  have saved : atFold fs f = q := by rw [atFold, pair]; rfl
  rw [← saved] at test ⊢
  exact explicit_cell done hf test hit ok col

end TargetRefits
