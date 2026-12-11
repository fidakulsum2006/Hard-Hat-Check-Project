import unittest
import cv2
import numpy as np
from detector import annotate, decode, Detection, _verified_findings, _person_match, _dedupe

class DetectorTest(unittest.TestCase):
    def test_decode(self):
        _, encoded = cv2.imencode(".png", np.zeros((40, 80, 3), np.uint8))
        self.assertEqual(decode(encoded.tobytes()).shape, (40, 80, 3))

    def test_reject_bad_input(self):
        for blob in (b"", b"invalid image"):
            with self.subTest(blob=blob), self.assertRaises(ValueError):
                decode(blob)

    def test_annotation_changes_copy(self):
        img = np.zeros((90, 90, 3), np.uint8)
        marked = annotate(img, [Detection(1, .8, (10, 10, 50, 50))])
        self.assertTrue(marked.any())
        self.assertFalse(img.any())

    def test_nested_boxes_collapse_without_merging_neighbors(self):
        broad = Detection(1, .82, (20, 30, 50, 65))
        small = Detection(1, .70, (26, 34, 42, 52))
        neighbor = Detection(1, .76, (45, 29, 67, 57))
        self.assertEqual(_dedupe([small, broad, neighbor]), [broad, neighbor])

    def test_face_beneath_a_helmet_is_not_a_separate_bare_head(self):
        hat = Detection(0, .80, (30, 30, 75, 53))
        same_worker = Detection(1, .84, (42, 50, 67, 83))
        adjacent_worker = Detection(1, .78, (78, 38, 110, 70))
        image = np.zeros((150, 200, 3), np.uint8)
        self.assertEqual(_verified_findings([hat, same_worker, adjacent_worker], image, None),
                         [hat, adjacent_worker])

    def test_bare_head_needs_plausible_location_in_person_box(self):
        head = Detection(1, .63, (26, 25, 49, 52))
        person = Detection(0, .87, (10, 22, 72, 133))
        false_torso = Detection(1, .87, (22, 67, 51, 93))
        self.assertEqual(_person_match(head, [person]), 0)
        self.assertIsNone(_person_match(false_torso, [person]))

if __name__ == "__main__":
    unittest.main()
