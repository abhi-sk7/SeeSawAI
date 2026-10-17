"""Counting people: the two things that used to make the number wrong.

  1. One round of detection missing somebody made them vanish from the count, so the
     number flickered between 2 and 3 while nothing in the scene changed.
  2. Somebody briefly hidden came back as a new track id, so the running total climbed
     all afternoon even with the same two people in the room.
"""
import unittest

from cctv_ai.camera_config import CameraRules
from cctv_ai.detectors.base import Detection
from cctv_ai.pipeline import CameraWorker
from cctv_ai.tracking import IouTracker


def person(x, y=50, w=40, h=100):
    return Detection("person", "person", 0.9, [x, y, x + w, y + h])


def worker():
    return CameraWorker("count", "clip.mp4", [], rules=CameraRules(camera_id="count"),
                        width=0, detect_async=False)


class SmoothedPeopleCountTest(unittest.TestCase):
    def test_one_missed_round_does_not_change_the_count(self):
        job = worker()
        for value in (3, 3, 3):
            job._record_people(value)
        job._record_people(2)          # one round lost somebody
        self.assertEqual(job.people_now(), 3)

    def test_a_person_who_really_arrives_is_counted(self):
        job = worker()
        for _ in range(5):
            job._record_people(2)
        for _ in range(3):
            job._record_people(3)      # three rounds later the median has moved
        self.assertEqual(job.people_now(), 3)

    def test_no_detections_yet_counts_zero(self):
        self.assertEqual(worker().people_now(), 0)

    def test_people_max_uses_the_smoothed_count(self):
        job = worker()
        for value in (1, 1, 5, 1, 1):          # one round split somebody into five boxes
            job._record_people(value)
            job.people_max = max(job.people_max, job.people_now())
        self.assertEqual(job.people_max, 1)


class TrackIdReuseTest(unittest.TestCase):
    def test_someone_briefly_hidden_keeps_their_id(self):
        tracker = IouTracker(min_hits=2, max_misses=2, reid_seconds=2.0)
        for step in range(4):
            tracker.update([person(100 + step * 4)], now=step * 0.2)
        self.assertEqual(tracker.confirmed_by_category, {"person": 1})

        for step in range(4, 8):               # walks behind a pillar, the track is dropped
            tracker.update([], now=step * 0.2)
        self.assertEqual(tracker.tracks, {})

        tracks = tracker.update([person(120)], now=1.6)   # comes out the other side
        self.assertEqual([t.track_id for t in tracks], [1])
        self.assertEqual(tracker.confirmed_by_category, {"person": 1})   # still one person
        self.assertEqual(tracker.revived, 1)

    def test_a_genuinely_new_person_gets_a_new_id(self):
        tracker = IouTracker(min_hits=1, max_misses=1, reid_seconds=2.0)
        tracker.update([person(100)], now=0.0)
        tracker.update([], now=0.2)
        tracker.update([], now=0.4)
        tracks = tracker.update([person(500)], now=0.6)   # far away: somebody else
        self.assertEqual([t.track_id for t in tracks], [2])
        self.assertEqual(tracker.confirmed_by_category, {"person": 2})

    def test_the_memory_of_a_lost_track_expires(self):
        tracker = IouTracker(min_hits=1, max_misses=1, reid_seconds=1.0)
        tracker.update([person(100)], now=0.0)
        tracker.update([], now=0.5)
        tracker.update([], now=1.0)
        self.assertEqual(tracker.tracks, {})
        tracks = tracker.update([person(100)], now=4.0)   # three seconds later: a new visit
        self.assertEqual([t.track_id for t in tracks], [2])
        self.assertEqual(tracker.revived, 0)

    def test_a_missed_round_still_reports_the_track(self):
        # report_misses=1: the box and the count survive one detection round with no match
        tracker = IouTracker(min_hits=1, max_misses=3, report_misses=1)
        tracker.update([person(100)], now=0.0)
        self.assertEqual(len(tracker.update([], now=0.2)), 1)   # missed once, still counted
        self.assertEqual(len(tracker.update([], now=0.4)), 0)   # missed twice, gone


if __name__ == "__main__":
    unittest.main()
