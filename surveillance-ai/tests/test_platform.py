"""The platform, tested without a camera, without a GPU and without a single trained model.

Everything here exercises the parts that decide whether the system is correct: the dataset
merge (which silently ruins a training run when it goes wrong), the PPE geometry, tracking
identity, the search parser, and module isolation.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai.common.datasets import DatasetSpec, merge                                   # noqa: E402
from ai.common.detection import Detection, contained_fraction, iou, region          # noqa: E402
from ai.common.registry import MODULES, Registry, load_client_registry              # noqa: E402
from ai.common.search import QueryError, ask, parse                                 # noqa: E402
from ai.common.tracking import Tracker                                              # noqa: E402


def person(x=0, y=0, w=60, h=160, **kw):
    return Detection("person", 0.9, [x, y, x + w, y + h], **kw)


def make_dataset(folder: Path, images: int, classes, rows_per_image=1, start=0):
    """A tiny YOLO dataset: coloured squares with label files."""
    import cv2
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "labels").mkdir(parents=True, exist_ok=True)
    for i in range(images):
        img = np.full((64, 64, 3), (i * 7 + start) % 255, np.uint8)
        cv2.imwrite(str(folder / "images" / f"{start + i:04d}.jpg"), img)
        rows = [f"{(i + j) % len(classes)} 0.5 0.5 0.3 0.3" for j in range(rows_per_image)]
        (folder / "labels" / f"{start + i:04d}.txt").write_text("\n".join(rows), encoding="utf-8")
    return folder


class DatasetMergeTest(unittest.TestCase):
    """The four ways merging datasets goes wrong, each one guarded."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_class_ids_are_remapped_not_concatenated(self):
        # dataset A calls helmet 0; dataset B calls it 1. Without remapping the model learns
        # that a helmet is sometimes a vest.
        make_dataset(self.root / "a", 10, ["helmet", "vest"])
        make_dataset(self.root / "b", 10, ["vest", "helmet"], start=100)
        specs = [
            DatasetSpec("a", "a", commercial=True, source_classes=["helmet", "vest"],
                        class_map={"helmet": "helmet", "vest": "safety-vest"}),
            DatasetSpec("b", "b", commercial=True, source_classes=["vest", "helmet"],
                        class_map={"helmet": "helmet", "vest": "safety-vest"}),
        ]
        report = merge(specs, ["helmet", "safety-vest"], self.root / "out", root=self.root)
        self.assertEqual(report.images, 20)
        self.assertGreater(report.per_class["helmet"], 0)
        self.assertGreater(report.per_class["safety-vest"], 0)

        ids = set()
        for label in (self.root / "out").rglob("*.txt"):
            for line in label.read_text().splitlines():
                if line.strip():
                    ids.add(int(line.split()[0]))
        self.assertTrue(ids <= {0, 1}, f"ids outside the unified list: {ids}")

    def test_duplicate_images_are_dropped(self):
        # the same photo in two datasets leaks between train and val and inflates the score
        make_dataset(self.root / "a", 10, ["helmet"])
        make_dataset(self.root / "b", 10, ["helmet"])          # identical content
        specs = [DatasetSpec(n, n, commercial=True, source_classes=["helmet"],
                             class_map={"helmet": "helmet"}) for n in ("a", "b")]
        report = merge(specs, ["helmet"], self.root / "out", root=self.root)
        self.assertEqual(report.duplicates_dropped, 10)
        self.assertEqual(report.images, 10)

    def test_unmapped_classes_are_dropped_and_counted(self):
        make_dataset(self.root / "a", 10, ["helmet", "tools"])
        spec = DatasetSpec("a", "a", commercial=True, source_classes=["helmet", "tools"],
                           class_map={"helmet": "helmet", "tools": None})
        report = merge([spec], ["helmet"], self.root / "out", root=self.root)
        self.assertGreater(report.labels_dropped, 0)
        self.assertEqual(report.per_class, {"helmet": report.per_class["helmet"]})

    def test_imbalance_and_missing_classes_are_warned_about(self):
        make_dataset(self.root / "a", 30, ["helmet"])
        spec = DatasetSpec("a", "a", commercial=True, source_classes=["helmet"],
                           class_map={"helmet": "helmet"})
        report = merge([spec], ["helmet", "gloves"], self.root / "out", root=self.root)
        self.assertEqual(report.per_class["gloves"], 0)
        self.assertTrue(any("gloves" in w for w in report.warnings()))

    def test_commercial_only_refuses_a_non_commercial_source(self):
        make_dataset(self.root / "nc", 10, ["helmet"])
        spec = DatasetSpec("nc", "nc", commercial=False, source_classes=["helmet"],
                           class_map={"helmet": "helmet"})
        with self.assertRaises(ValueError):
            merge([spec], ["helmet"], self.root / "out", root=self.root, commercial_only=True)

    def test_licence_contamination_is_reported(self):
        make_dataset(self.root / "ok", 10, ["helmet"])
        make_dataset(self.root / "nc", 10, ["helmet"], start=500)
        specs = [
            DatasetSpec("ok", "ok", commercial=True, source_classes=["helmet"],
                        class_map={"helmet": "helmet"}),
            DatasetSpec("nc", "nc", commercial=False, source_classes=["helmet"],
                        class_map={"helmet": "helmet"}),
        ]
        report = merge(specs, ["helmet"], self.root / "out", root=self.root)
        self.assertFalse(report.commercial_safe)
        self.assertIn("nc", report.non_commercial_sources)

    def test_negatives_are_kept_not_skipped(self):
        # images with no label file are the ones that teach the model not to over-trigger
        folder = make_dataset(self.root / "a", 10, ["helmet"])
        import cv2
        for i in range(5):     # distinct content, or the dedup correctly eats them
            cv2.imwrite(str(folder / "images" / f"neg{i}.jpg"),
                        np.full((64, 64, 3), 200 + i, np.uint8))
        spec = DatasetSpec("a", "a", commercial=True, source_classes=["helmet"],
                           class_map={"helmet": "helmet"})
        report = merge([spec], ["helmet"], self.root / "out", root=self.root)
        self.assertEqual(report.images, 15)
        self.assertEqual(report.empty_images, 5)

    def test_data_yaml_is_written_with_the_unified_classes(self):
        make_dataset(self.root / "a", 10, ["helmet"])
        spec = DatasetSpec("a", "a", commercial=True, source_classes=["helmet"],
                           class_map={"helmet": "helmet"})
        merge([spec], ["helmet", "safety-vest"], self.root / "out", root=self.root)
        text = (self.root / "out" / "data.yaml").read_text()
        self.assertIn("nc: 2", text)
        self.assertIn("0: helmet", text)
        self.assertIn("1: safety-vest", text)


class PpeGeometryTest(unittest.TestCase):
    """Why a helmet is matched to a person by containment, not by IoU."""

    def test_iou_fails_where_containment_works(self):
        worker = [100, 100, 160, 260]                 # 60 x 160
        helmet = [115, 105, 145, 125]                 # small, clearly on the head
        self.assertLess(iou(worker, helmet), 0.1, "IoU is near zero for a correct match")
        self.assertGreater(contained_fraction(helmet, worker), 0.9)

    def test_head_region_rejects_a_helmet_being_carried(self):
        worker = [100, 100, 160, 260]
        head = region(worker, 0.0, 0.0, 1.0, 0.30)
        on_head = [115, 105, 145, 125]
        in_hand = [115, 215, 145, 235]                # same person, down by the hip
        self.assertGreater(contained_fraction(on_head, head), 0.8)
        self.assertLess(contained_fraction(in_hand, head), 0.1)

    def test_region_slices_a_box_by_fractions(self):
        self.assertEqual(region([0, 0, 100, 200], 0, 0, 1, 0.25), [0, 0, 100, 50])


class TrackingTest(unittest.TestCase):
    def test_a_moving_object_keeps_its_id(self):
        tracker = Tracker(min_hits=2)
        ids = set()
        for step in range(8):
            for track in tracker.track([person(x=10 + 5 * step)], now=step * 0.2):
                ids.add(track.track_id)
        self.assertEqual(ids, {1})
        self.assertEqual(tracker.totals, {"person": 1})

    def test_someone_briefly_hidden_is_not_counted_twice(self):
        tracker = Tracker(min_hits=2, max_misses=2, reid_seconds=2.0)
        for step in range(4):
            tracker.track([person(x=100 + 4 * step)], now=step * 0.2)
        for step in range(4, 8):
            tracker.track([], now=step * 0.2)          # behind a pillar
        tracker.track([person(x=120)], now=1.6)        # out the other side
        self.assertEqual(tracker.totals, {"person": 1})
        self.assertEqual(tracker.revived, 1)

    def test_tracking_can_be_limited_to_one_label(self):
        tracker = Tracker(min_hits=1)
        frame = [person(x=0), Detection("bag", 0.8, [200, 200, 240, 240])]
        tracked = tracker.track(frame, now=0.0, labels={"bag"})
        self.assertEqual([t.label for t in tracked], ["bag"])
        self.assertEqual(tracker.totals, {"bag": 1})

    def test_detections_get_their_track_id_back(self):
        tracker = Tracker(min_hits=1)
        box = person(x=10)
        tracker.track([box], now=0.0)
        self.assertEqual(box.track_id, 1)

    def test_speed_and_agitation_separate_walking_from_struggling(self):
        walker, fighter = Tracker(min_hits=1), Tracker(min_hits=1)
        for step in range(20):
            walker.track([person(x=10 + 12 * step)], now=step * 0.1)
            fighter.track([person(x=200 + (18 if step % 2 else -18))], now=step * 0.1)
        w, f = walker.active()[0], fighter.active()[0]
        self.assertGreater(w.speed(1.0), f.speed(1.0), "the walker gets somewhere")
        self.assertGreater(f.agitation(1.5), w.agitation(1.5), "the fighter does not")


class SearchTest(unittest.TestCase):
    ITEMS = [
        {"label": "person", "camera": "CAM-001", "track_id": 1,
         "attrs": {"colour": {"name": "red"}}},
        {"label": "person", "camera": "CAM-001", "track_id": 2,
         "attrs": {"colour": {"name": "blue"}}},
        {"label": "person", "camera": "CAM-002", "track_id": 3,
         "attrs": {"colour": {"name": "red"}, "activity": "running"}},
        {"label": "car", "camera": "CAM-002", "track_id": 4, "attrs": {"colour": {"name": "red"}}},
        {"label": "person", "camera": "CAM-002", "track_id": 5,
         "attrs": {"ppe": ["no-helmet"]}},
    ]

    def test_counting_a_colour(self):
        answer = ask("how many people are wearing a red shirt?", self.ITEMS)
        self.assertEqual(answer.count, 2)
        self.assertEqual(answer.by_camera, {"CAM-001": 1, "CAM-002": 1})

    def test_hinglish_counts_the_same(self):
        self.assertEqual(ask("red car kitne hai", self.ITEMS).count, 1)

    def test_a_filter_on_state(self):
        self.assertEqual(ask("how many people are running", self.ITEMS).count, 1)

    def test_a_filter_on_camera(self):
        self.assertEqual(ask("how many people on camera 1", self.ITEMS).count, 2)

    def test_a_ppe_question(self):
        self.assertEqual(ask("how many people without helmet", self.ITEMS).count, 1)

    def test_the_count_comes_from_the_data_not_from_language(self):
        answer = ask("how many people are wearing a red shirt?", [])
        self.assertEqual(answer.count, 0)
        self.assertIn("No persons", answer.answer)

    def test_time_words_are_understood(self):
        self.assertEqual(parse("how many cars today").time_range.kind, "today")
        self.assertEqual(parse("how many cars yesterday").time_range.kind, "yesterday")
        self.assertEqual(parse("how many cars between 2 pm and 4 pm").time_range.kind, "range")
        self.assertEqual(parse("how many cars right now").time_range.kind, "now")

    def test_an_unanswerable_question_is_refused_not_guessed(self):
        with self.assertRaises(QueryError):
            parse("is anyone behaving suspiciously?")

    def test_an_unknown_filter_is_refused(self):
        from ai.common.search import StructuredQuery, validate
        with self.assertRaises(QueryError):
            validate(StructuredQuery(filters={"secret_column": "x"}))


class RegistryTest(unittest.TestCase):
    def test_every_module_has_a_config_that_loads(self):
        registry = Registry(root=ROOT)
        for key in MODULES:
            config = registry.config(key)
            self.assertEqual(config.key, key)
            self.assertTrue(config.name)
            self.assertTrue(config.datasets, f"{key} lists no datasets")

    def test_dependencies_decide_the_order(self):
        order = Registry(root=ROOT).order()
        self.assertLess(order.index("person"), order.index("ppe"))
        self.assertLess(order.index("person"), order.index("crowd"))

    def test_a_disabled_module_is_not_in_the_order(self):
        registry = Registry(enabled=["person", "fire_smoke"], root=ROOT)
        self.assertEqual(set(registry.order()), {"person", "fire_smoke"})
        self.assertNotIn("ppe", registry.order())

    def test_disabling_a_dependency_drops_the_dependent_requirement(self):
        registry = Registry(enabled=["ppe"], root=ROOT)
        self.assertEqual(registry.order(), ["ppe"])   # runs alone, with no person boxes

    def test_clients_get_different_module_sets(self):
        features = ROOT / "configs" / "features.yaml"
        warehouse = load_client_registry(features, "acme_warehouse", root=ROOT)
        site = load_client_registry(features, "buildco_site", root=ROOT)
        self.assertIn("vehicle", warehouse.enabled)
        self.assertNotIn("ppe", warehouse.enabled)
        self.assertIn("ppe", site.enabled)
        self.assertNotIn("vehicle", site.enabled)

    def test_the_catalogue_reports_licence_safety(self):
        entries = {e["key"]: e for e in Registry(root=ROOT).catalogue()}
        self.assertFalse(entries["person"]["commercial_safe"], "CrowdHuman is non-commercial")
        self.assertIn("crowdhuman", (entries["person"]["licence"] or "").lower())

    def test_enable_and_disable(self):
        registry = Registry(enabled=["person"], root=ROOT)
        registry.enable("fire_smoke")
        self.assertIn("fire_smoke", registry.order())
        registry.disable("fire_smoke")
        self.assertNotIn("fire_smoke", registry.order())


class ModuleIsolationTest(unittest.TestCase):
    def test_a_module_with_no_weights_reports_it_instead_of_crashing(self):
        registry = Registry(root=ROOT)
        missing = registry.missing()
        self.assertIn("ppe", missing, "no PPE model has been trained yet")
        # crowd, fight and activity_fall deliberately work without weights (box counting,
        # the agitation heuristic, the box-shape fall rule), so they still load. The ones
        # that genuinely need a model are skipped instead of raising.
        loaded = {m.key for m in registry.active(skip_missing=True)}
        self.assertNotIn("ppe", loaded)
        self.assertNotIn("fire_smoke", loaded)
        self.assertTrue(loaded <= {"person", "vehicle", "crowd", "fight", "activity_fall"}, loaded)

    def test_asking_for_a_missing_module_says_how_to_fix_it(self):
        from ai.common.registry import ModuleNotAvailable
        with self.assertRaises(ModuleNotAvailable) as ctx:
            Registry(root=ROOT).get("ppe")
        self.assertIn("scripts/train.py", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
