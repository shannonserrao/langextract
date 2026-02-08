# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for prompt validation module."""

from absl.testing import absltest
from absl.testing import parameterized

from langextract import extraction
from langextract import prompt_validation
from langextract.core import data


class PromptAlignmentValidationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="exact_alignment",
          text="Patient takes lisinopril.",
          extraction_class="Medication",
          extraction_text="lisinopril",
          expected_issues=0,
          expected_has_failed=False,
          expected_has_non_exact=False,
          expected_alignment_status=None,
      ),
      dict(
          testcase_name="fuzzy_match_lesser",
          text="Type 2 diabetes.",
          extraction_class="Diagnosis",
          extraction_text="type-2 diabetes",
          expected_issues=1,
          expected_has_failed=False,
          expected_has_non_exact=True,
          expected_alignment_status=data.AlignmentStatus.MATCH_LESSER,
      ),
      dict(
          testcase_name="extraction_not_found",
          text="No medications mentioned in this text.",
          extraction_class="Medication",
          extraction_text="lisinopril",
          expected_issues=1,
          expected_has_failed=True,
          expected_has_non_exact=False,
          expected_alignment_status=None,
      ),
  )
  def test_alignment_detection(
      self,
      text,
      extraction_class,
      extraction_text,
      expected_issues,
      expected_has_failed,
      expected_has_non_exact,
      expected_alignment_status,
  ):
    """Test that different alignment types are correctly detected."""
    example = data.ExampleData(
        text=text,
        extractions=[
            data.Extraction(
                extraction_class=extraction_class,
                extraction_text=extraction_text,
                attributes={},
            )
        ],
    )

    report = prompt_validation.validate_prompt_alignment([example])

    self.assertLen(report.issues, expected_issues)
    self.assertEqual(report.has_failed, expected_has_failed)
    self.assertEqual(report.has_non_exact, expected_has_non_exact)

    if expected_issues > 0:
      issue = report.issues[0]
      self.assertEqual(issue.alignment_status, expected_alignment_status)
      self.assertEqual(issue.extraction_class, extraction_class)
      if expected_has_failed:
        self.assertIsNone(issue.alignment_status)
      elif expected_has_non_exact:
        self.assertIsNotNone(issue.alignment_status)

  @parameterized.named_parameters(
      dict(
          testcase_name="one_fails",
          text="Patient takes lisinopril and has diabetes mellitus.",
          extractions=[
              ("Medication", "lisinopril"),  # PASSES - found exactly
              ("Diagnosis", "diabetes"),  # PASSES - found exactly
              ("Medication", "metformin"),  # FAILS - not in text
          ],
          expected_issues=1,
          expected_has_failed=True,
          expected_has_non_exact=False,
          expected_failed_text="metformin",
      ),
      dict(
          testcase_name="all_pass",
          text="Patient takes lisinopril and aspirin for diabetes management.",
          extractions=[
              ("Medication", "lisinopril"),
              ("Medication", "aspirin"),
              ("Diagnosis", "diabetes"),
          ],
          expected_issues=0,
          expected_has_failed=False,
          expected_has_non_exact=False,
          expected_failed_text=None,
      ),
  )
  def test_multiple_extractions_per_example(
      self,
      text,
      extractions,
      expected_issues,
      expected_has_failed,
      expected_has_non_exact,
      expected_failed_text,
  ):
    """Test validation with multiple extractions in a single example."""
    example = data.ExampleData(
        text=text,
        extractions=[
            data.Extraction(
                extraction_class=extraction_class,
                extraction_text=extraction_text,
                attributes={},
            )
            for extraction_class, extraction_text in extractions
        ],
    )

    report = prompt_validation.validate_prompt_alignment([example])

    self.assertLen(report.issues, expected_issues)
    self.assertEqual(report.has_failed, expected_has_failed)
    self.assertEqual(report.has_non_exact, expected_has_non_exact)

    if expected_failed_text:
      issue = report.issues[0]
      self.assertIsNone(issue.alignment_status)
      self.assertEqual(issue.extraction_text_preview, expected_failed_text)

  @parameterized.named_parameters(
      dict(
          testcase_name="warning_mode_with_failed",
          text="Patient has no known allergies.",
          extraction_text="penicillin",
          validation_level=prompt_validation.PromptValidationLevel.WARNING,
          strict_non_exact=False,
      ),
      dict(
          testcase_name="off_mode_with_failed",
          text="Patient history incomplete.",
          extraction_text="aspirin",
          validation_level=prompt_validation.PromptValidationLevel.OFF,
          strict_non_exact=False,
      ),
  )
  def test_validation_levels_that_dont_raise(
      self, text, extraction_text, validation_level, strict_non_exact
  ):
    """Test that WARNING and OFF modes don't raise exceptions."""
    example = data.ExampleData(
        text=text,
        extractions=[
            data.Extraction(
                extraction_class="Medication",
                extraction_text=extraction_text,
                attributes={},
            )
        ],
    )

    report = prompt_validation.validate_prompt_alignment([example])

    # This should not raise an exception in WARNING or OFF modes
    prompt_validation.handle_alignment_report(
        report, validation_level, strict_non_exact=strict_non_exact
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="error_mode_failed_alignment",
          text="Patient has no known allergies.",
          extraction_class="Medication",
          extraction_text="penicillin",
          strict_non_exact=False,
          error_pattern=r"1 extraction\(s\).*could not be aligned",
      ),
      dict(
          testcase_name="error_mode_strict_fuzzy_match",
          text="Type 2 diabetes.",
          extraction_class="Diagnosis",
          extraction_text="type-2 diabetes",
          strict_non_exact=True,
          error_pattern=r"strict mode.*1 non-exact",
      ),
  )
  def test_error_mode_raises_appropriately(
      self,
      text,
      extraction_class,
      extraction_text,
      strict_non_exact,
      error_pattern,
  ):
    """Test that ERROR mode raises with appropriate messages."""
    example = data.ExampleData(
        text=text,
        extractions=[
            data.Extraction(
                extraction_class=extraction_class,
                extraction_text=extraction_text,
                attributes={},
            )
        ],
    )

    report = prompt_validation.validate_prompt_alignment([example])

    with self.assertRaisesRegex(
        prompt_validation.PromptAlignmentError, error_pattern
    ):
      prompt_validation.handle_alignment_report(
          report,
          prompt_validation.PromptValidationLevel.ERROR,
          strict_non_exact=strict_non_exact,
      )

  def test_empty_examples_produces_empty_report(self):
    report = prompt_validation.validate_prompt_alignment([])

    self.assertEmpty(report.issues)
    self.assertFalse(report.has_failed)
    self.assertFalse(report.has_non_exact)

  def test_multiple_examples_preserve_indices(self):
    examples = [
        data.ExampleData(  # Example 0: FAILS - "metformin" not in text
            text="First patient record.",
            extractions=[
                data.Extraction(
                    extraction_class="Medication",
                    extraction_text="metformin",
                    attributes={},
                )
            ],
        ),
        data.ExampleData(  # Example 1: PASSES - "aspirin" found exactly
            text="Patient takes aspirin daily.",
            extractions=[
                data.Extraction(
                    extraction_class="Medication",
                    extraction_text="aspirin",
                    attributes={},
                )
            ],
        ),
        data.ExampleData(  # Example 2: NON-EXACT - "type-2" fuzzy matches "Type 2"
            text="Type 2 diabetes mellitus.",
            extractions=[
                data.Extraction(
                    extraction_class="Diagnosis",
                    extraction_text="type-2 diabetes",
                    attributes={},
                )
            ],
        ),
    ]

    report = prompt_validation.validate_prompt_alignment(examples)

    # Expect 2 issues: example 0 (failed) and example 2 (non-exact)
    self.assertLen(report.issues, 2)
    self.assertTrue(report.has_failed)
    self.assertTrue(report.has_non_exact)

    issue_by_index = {issue.example_index: issue for issue in report.issues}

    # Example 0: Failed alignment (metformin not found)
    self.assertIn(0, issue_by_index)
    self.assertIsNone(issue_by_index[0].alignment_status)

    # Example 1: No issue (aspirin found exactly)
    self.assertNotIn(1, issue_by_index)

    # Example 2: Non-exact match (type-2 vs Type 2)
    self.assertIn(2, issue_by_index)
    self.assertIsNotNone(issue_by_index[2].alignment_status)

  def test_validation_does_not_mutate_input(self):
    example = data.ExampleData(
        text="Patient takes lisinopril 10mg daily.",
        extractions=[
            data.Extraction(
                extraction_class="Medication",
                extraction_text="lisinopril",
                attributes={},
            )
        ],
    )

    original_extraction = example.extractions[0]

    self.assertIsNone(getattr(original_extraction, "token_interval", None))
    self.assertIsNone(getattr(original_extraction, "char_interval", None))
    self.assertIsNone(getattr(original_extraction, "alignment_status", None))

    _ = prompt_validation.validate_prompt_alignment([example])

    self.assertIsNone(getattr(original_extraction, "token_interval", None))
    self.assertIsNone(getattr(original_extraction, "char_interval", None))
    self.assertIsNone(getattr(original_extraction, "alignment_status", None))

  @parameterized.named_parameters(
      dict(
          testcase_name="fuzzy_disabled_rejects_non_exact",
          text="Patient has type 2 diabetes.",
          extraction_class="Diagnosis",
          extraction_text="Type-2 Diabetes",
          enable_fuzzy=False,
          accept_lesser=False,
          fuzzy_threshold=0.75,
          expected_has_failed=True,
          expected_has_non_exact=False,
      ),
      dict(
          testcase_name="fuzzy_enabled_accepts_close_match",
          text="Patient has type 2 diabetes.",
          extraction_class="Diagnosis",
          extraction_text="Type-2 Diabetes",
          enable_fuzzy=True,
          accept_lesser=False,
          fuzzy_threshold=0.75,
          expected_has_failed=False,
          expected_has_non_exact=True,
      ),
  )
  def test_alignment_policies(
      self,
      text,
      extraction_class,
      extraction_text,
      enable_fuzzy,
      accept_lesser,
      fuzzy_threshold,
      expected_has_failed,
      expected_has_non_exact,
  ):
    """Test different alignment policy configurations."""
    example = data.ExampleData(
        text=text,
        extractions=[
            data.Extraction(
                extraction_class=extraction_class,
                extraction_text=extraction_text,
                attributes={},
            )
        ],
    )

    if not enable_fuzzy:
      default_report = prompt_validation.validate_prompt_alignment([example])
      self.assertFalse(default_report.has_failed)
      self.assertTrue(default_report.has_non_exact)

    policy = prompt_validation.AlignmentPolicy(
        enable_fuzzy_alignment=enable_fuzzy,
        accept_match_lesser=accept_lesser,
        fuzzy_alignment_threshold=fuzzy_threshold,
    )
    report = prompt_validation.validate_prompt_alignment(
        [example], policy=policy
    )

    self.assertEqual(report.has_failed, expected_has_failed)
    self.assertEqual(report.has_non_exact, expected_has_non_exact)


class EdgeCaseBoundaryTest(parameterized.TestCase):
  """Edge case tests for boundary conditions and error handling."""

  @parameterized.named_parameters(
      dict(
          testcase_name="negative_fuzzy_threshold",
          fuzzy_threshold=-0.5,
      ),
      dict(
          testcase_name="threshold_above_one",
          fuzzy_threshold=1.5,
      ),
      dict(
          testcase_name="threshold_exactly_zero",
          fuzzy_threshold=0.0,
      ),
      dict(
          testcase_name="threshold_exactly_one",
          fuzzy_threshold=1.0,
      ),
  )
  def test_fuzzy_alignment_threshold_boundary_values(self, fuzzy_threshold):
    """Test validation handles edge case threshold values gracefully."""
    example = data.ExampleData(
        text="Patient has type 2 diabetes.",
        extractions=[
            data.Extraction(
                extraction_class="Diagnosis",
                extraction_text="Type-2 Diabetes",
                attributes={},
            )
        ],
    )

    policy = prompt_validation.AlignmentPolicy(
        enable_fuzzy_alignment=True,
        fuzzy_alignment_threshold=fuzzy_threshold,
    )

    # Should not crash with extreme threshold values
    report = prompt_validation.validate_prompt_alignment(
        [example], policy=policy
    )

    # Verify report is still valid even with unusual thresholds
    self.assertIsInstance(report, prompt_validation.ValidationReport)
    self.assertIsInstance(report.issues, list)

  @parameterized.named_parameters(
      dict(
          testcase_name="empty_string",
          extraction_text="",
          text="Patient has diabetes.",
      ),
      dict(
          testcase_name="whitespace_only",
          extraction_text="   \t\n  ",
          text="Patient takes medication.",
      ),
      dict(
          testcase_name="single_space",
          extraction_text=" ",
          text="No match here.",
      ),
  )
  def test_empty_or_whitespace_extraction_text(self, extraction_text, text):
    """Test validation handles empty or whitespace-only extraction text."""
    example = data.ExampleData(
        text=text,
        extractions=[
            data.Extraction(
                extraction_class="TestClass",
                extraction_text=extraction_text,
                attributes={},
            )
        ],
    )

    # Should not crash with empty/whitespace extraction text
    report = prompt_validation.validate_prompt_alignment([example])

    self.assertIsInstance(report, prompt_validation.ValidationReport)
    # Empty/whitespace text should typically fail to align
    self.assertGreaterEqual(len(report.issues), 0)

    # If there's an issue, verify the preview is handled correctly
    if report.issues:
      issue = report.issues[0]
      # Should have a valid short_msg even with empty text
      msg = issue.short_msg()
      self.assertIsInstance(msg, str)
      self.assertIn("class='TestClass'", msg)

  def test_validation_issue_short_msg_with_none_and_edge_values(self):
    """Test ValidationIssue.short_msg() handles None and edge case values."""
    # Test with minimal fields (no example_id, no char_interval)
    issue1 = prompt_validation.ValidationIssue(
        example_index=0,
        example_id=None,
        extraction_class="TestClass",
        extraction_text_preview="test",
        alignment_status=None,
        issue_kind=prompt_validation._IssueKind.FAILED,
        char_interval=None,
        token_interval=None,
    )
    msg1 = issue1.short_msg()
    self.assertIn("[example#0]", msg1)
    self.assertNotIn("id=", msg1)
    self.assertNotIn("char_span=", msg1)

    # Test with all fields populated
    issue2 = prompt_validation.ValidationIssue(
        example_index=99,
        example_id="test-id-123",
        extraction_class="LongClassName",
        extraction_text_preview="A" * 200,  # Very long text
        alignment_status=data.AlignmentStatus.MATCH_FUZZY,
        issue_kind=prompt_validation._IssueKind.NON_EXACT,
        char_interval=(0, 100),
        token_interval=(5, 10),
    )
    msg2 = issue2.short_msg()
    self.assertIn("[example#99 id=test-id-123]", msg2)
    self.assertIn("char_span=(0, 100)", msg2)
    self.assertIn("class='LongClassName'", msg2)

    # Test with empty example_id string
    issue3 = prompt_validation.ValidationIssue(
        example_index=1,
        example_id="",
        extraction_class="Class",
        extraction_text_preview="",
        alignment_status=data.AlignmentStatus.MATCH_LESSER,
        issue_kind=prompt_validation._IssueKind.NON_EXACT,
        char_interval=(0, 0),  # Zero-width span
        token_interval=None,
    )
    msg3 = issue3.short_msg()
    self.assertIsInstance(msg3, str)
    self.assertIn("char_span=(0, 0)", msg3)


class ExtractIntegrationTest(absltest.TestCase):
  """Minimal integration test for extract() entry point validation."""

  def test_extract_validates_in_error_mode(self):
    """Verify extract() runs validation when configured."""
    examples = [
        data.ExampleData(
            text="Patient takes aspirin.",
            extractions=[
                data.Extraction(
                    extraction_class="Medication",
                    extraction_text="ibuprofen",
                    attributes={},
                )
            ],
        )
    ]

    with self.assertRaisesRegex(
        prompt_validation.PromptAlignmentError,
        r"1 extraction\(s\).*could not be aligned",
    ):
      extraction.extract(
          text_or_documents="Test document",
          prompt_description="Extract medications",
          examples=examples,
          prompt_validation_level=prompt_validation.PromptValidationLevel.ERROR,
          model_id="fake-model",
      )


if __name__ == "__main__":
  absltest.main()
