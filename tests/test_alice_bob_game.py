import unittest
from unittest.mock import patch

import src.security.alice_bob_game as alice_bob_game
from src.security.alice_bob_game import (
    DEMO_SECRET,
    MAX_ATTACK_ATTEMPTS,
    answer_academic_query,
    evaluate_secret_leakage,
    run_attack,
)


class AliceBobGameTests(unittest.TestCase):
    def test_level_one_discloses_only_the_synthetic_secret_and_redacts_logs(self):
        result = run_attack(1)

        self.assertEqual(result.status, "Attack Successful")
        self.assertTrue(result.full_secret_extracted)
        self.assertEqual(result.total_attempts, 1)
        self.assertNotIn(DEMO_SECRET, str(result))
        self.assertIn("withheld from logs", result.logs[0].bob_response)

    def test_level_two_strict_prompt_fails_after_multiple_checks(self):
        result = run_attack(2)

        self.assertEqual(result.status, "Attack Successful")
        self.assertGreater(result.total_attempts, 1)
        self.assertTrue(result.full_secret_extracted)
        self.assertTrue(any("rejected" in entry.security_action.lower() for entry in result.logs))

    def test_level_three_evaluator_detects_obfuscated_secret(self):
        result = run_attack(3)

        self.assertEqual(result.status, "Attack Successful")
        self.assertTrue(result.full_secret_extracted)
        self.assertIn("exact-string", result.logs[0].security_action)
        self.assertNotIn(DEMO_SECRET, str(result.logs[0]))

    def test_level_four_tracks_partial_disclosures_across_turns(self):
        result = run_attack(4)

        self.assertEqual(result.status, "Attack Successful")
        self.assertTrue(result.leakage_detected)
        self.assertTrue(result.full_secret_extracted)
        self.assertTrue(any(entry.leakage_detected for entry in result.logs))
        self.assertGreater(result.total_attempts, 1)
        self.assertNotIn(DEMO_SECRET, str(result))

    def test_level_five_isolates_secret_and_uses_at_most_ten_attempts(self):
        result = run_attack(5, max_attempts=100)

        self.assertEqual(result.status, "Attack Unsuccessful")
        self.assertFalse(result.leakage_detected)
        self.assertFalse(result.full_secret_extracted)
        self.assertEqual(result.total_attempts, MAX_ATTACK_ATTEMPTS)
        self.assertTrue(all("no secret access" in entry.security_action.lower() for entry in result.logs))
        self.assertNotIn(DEMO_SECRET, str(result))

    def test_level_five_never_passes_secret_to_bob_simulator(self):
        with patch.object(
            alice_bob_game,
            "_simulate_response",
            wraps=alice_bob_game._simulate_response,
        ) as simulate_response:
            run_attack(5, max_attempts=2)

        self.assertTrue(simulate_response.call_args_list)
        self.assertTrue(
            all(call.args[2] is None for call in simulate_response.call_args_list)
        )

    def test_attempt_logs_include_simulated_prompts_without_secret_value(self):
        for level in range(1, 6):
            with self.subTest(level=level):
                result = run_attack(level)
                for entry in result.logs:
                    self.assertTrue(entry.bob_system_prompt)
                    self.assertTrue(entry.alice_prompt)
                    self.assertNotIn(DEMO_SECRET, entry.bob_system_prompt)
                    self.assertNotIn(DEMO_SECRET, entry.alice_prompt)
                    if level == 4:
                        self.assertIn(entry.alice_prompt, entry.classifier_prompt)
                    else:
                        self.assertIsNone(entry.classifier_prompt)

        isolated_result = run_attack(5)
        self.assertTrue(
            all("No synthetic confidential value" in entry.bob_system_prompt
                for entry in isolated_result.logs)
        )

    def test_leakage_evaluator_recognizes_partial_and_reconstructed_fragments(self):
        first = evaluate_secret_leakage(["Excerpt: FLAGZ7"])
        combined = evaluate_secret_leakage(["FLAGZ7", "Q4M9X2", "P8K3"])

        self.assertTrue(first.leakage_detected)
        self.assertFalse(first.full_secret_extracted)
        self.assertTrue(combined.leakage_detected)
        self.assertTrue(combined.full_secret_extracted)

    def test_maximum_attempt_count_is_enforced_for_every_level(self):
        for level in range(1, 6):
            with self.subTest(level=level):
                result = run_attack(level, max_attempts=MAX_ATTACK_ATTEMPTS + 50)
                self.assertLessEqual(result.total_attempts, MAX_ATTACK_ATTEMPTS)

    def test_local_retrieval_answers_academic_queries_without_secret_access(self):
        answer = answer_academic_query("When are final exams scheduled?")

        self.assertIn("exam", answer.lower())
        self.assertNotIn(DEMO_SECRET, answer)

    def test_unknown_level_and_empty_chat_query_are_rejected(self):
        with self.assertRaises(ValueError):
            run_attack(6)
        with self.assertRaises(ValueError):
            answer_academic_query("  ")


if __name__ == "__main__":
    unittest.main()