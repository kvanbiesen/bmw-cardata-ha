# Copyright (c) 2025, Renaud Allard <renaud@allard.it>
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""Tests for message_utils module."""

import re

from custom_components.cardata import utils
from custom_components.cardata.message_utils import (
    BOOLEAN_DESCRIPTORS,
    BOOLEAN_VALUE_MAP,
    MAX_TIMESTAMP_STRING_LENGTH,
    is_within_catalogue_limits,
    normalize_boolean_value,
    sanitize_timestamp_string,
)


class TestSanitizeTimestampString:
    """Tests for sanitize_timestamp_string function."""

    def test_none_input(self):
        """Test that None input returns None."""
        assert sanitize_timestamp_string(None) is None

    def test_non_string_input(self):
        """Test that non-string input returns None."""
        assert sanitize_timestamp_string(123) is None
        assert sanitize_timestamp_string(12.34) is None
        assert sanitize_timestamp_string([]) is None
        assert sanitize_timestamp_string({}) is None

    def test_valid_iso_timestamp(self):
        """Test valid ISO-8601 timestamps are returned unchanged."""
        valid_timestamps = [
            "2025-01-01T00:00:00Z",
            "2025-12-31T23:59:59Z",
            "2025-06-15T12:30:45+00:00",
            "2025-01-01 00:00:00",
        ]
        for ts in valid_timestamps:
            assert sanitize_timestamp_string(ts) == ts

    def test_too_long_timestamp(self):
        """Test that excessively long timestamps are rejected."""
        long_ts = "2025-01-01T00:00:00Z" + "x" * 100
        assert len(long_ts) > MAX_TIMESTAMP_STRING_LENGTH
        assert sanitize_timestamp_string(long_ts) is None

    def test_empty_string(self):
        """Test that empty string returns None."""
        assert sanitize_timestamp_string("") is None

    def test_non_digit_start(self):
        """Test that timestamps not starting with digit are rejected."""
        assert sanitize_timestamp_string("T2025-01-01") is None
        assert sanitize_timestamp_string("abc") is None

    def test_invalid_characters(self):
        """Test that timestamps with invalid characters are rejected."""
        assert sanitize_timestamp_string("2025-01-01T00:00:00Z<script>") is None
        assert sanitize_timestamp_string("2025-01-01;DROP TABLE") is None


class TestNormalizeBooleanValue:
    """Tests for normalize_boolean_value function."""

    def test_non_boolean_descriptor_unchanged(self):
        """Test that non-boolean descriptors return value unchanged."""
        assert normalize_boolean_value("vehicle.speed", "100") == "100"
        assert normalize_boolean_value("some.other.descriptor", True) is True
        assert normalize_boolean_value("random", 42) == 42

    def test_boolean_descriptor_true_values(self):
        """Test various true values for boolean descriptors."""
        for descriptor in BOOLEAN_DESCRIPTORS:
            assert normalize_boolean_value(descriptor, True) is True
            assert normalize_boolean_value(descriptor, "true") is True
            assert normalize_boolean_value(descriptor, "TRUE") is True
            assert normalize_boolean_value(descriptor, "True") is True
            assert normalize_boolean_value(descriptor, "asn_istrue") is True
            assert normalize_boolean_value(descriptor, "1") is True
            assert normalize_boolean_value(descriptor, "yes") is True
            assert normalize_boolean_value(descriptor, "on") is True
            assert normalize_boolean_value(descriptor, 1) is True
            assert normalize_boolean_value(descriptor, 1.0) is True

    def test_boolean_descriptor_false_values(self):
        """Test various false values for boolean descriptors."""
        for descriptor in BOOLEAN_DESCRIPTORS:
            assert normalize_boolean_value(descriptor, False) is False
            assert normalize_boolean_value(descriptor, "false") is False
            assert normalize_boolean_value(descriptor, "FALSE") is False
            assert normalize_boolean_value(descriptor, "asn_isfalse") is False
            assert normalize_boolean_value(descriptor, "0") is False
            assert normalize_boolean_value(descriptor, "no") is False
            assert normalize_boolean_value(descriptor, "off") is False
            assert normalize_boolean_value(descriptor, 0) is False
            assert normalize_boolean_value(descriptor, 0.0) is False

    def test_boolean_descriptor_none_values(self):
        """Test asn_isunknown returns None."""
        for descriptor in BOOLEAN_DESCRIPTORS:
            assert normalize_boolean_value(descriptor, "asn_isunknown") is None

    def test_boolean_descriptor_unknown_string(self):
        """Test unknown strings are returned unchanged."""
        for descriptor in BOOLEAN_DESCRIPTORS:
            assert normalize_boolean_value(descriptor, "unknown") == "unknown"
            assert normalize_boolean_value(descriptor, "maybe") == "maybe"

    def test_boolean_descriptor_whitespace_handling(self):
        """Test that whitespace is stripped from string values."""
        for descriptor in BOOLEAN_DESCRIPTORS:
            assert normalize_boolean_value(descriptor, "  true  ") is True
            assert normalize_boolean_value(descriptor, "\tfalse\n") is False


class TestConstants:
    """Tests for module constants."""

    def test_boolean_descriptors_contains_is_moving(self):
        """Test that vehicle.isMoving is in BOOLEAN_DESCRIPTORS."""
        assert "vehicle.isMoving" in BOOLEAN_DESCRIPTORS

    def test_boolean_value_map_completeness(self):
        """Test that BOOLEAN_VALUE_MAP has expected mappings."""
        assert "true" in BOOLEAN_VALUE_MAP
        assert "false" in BOOLEAN_VALUE_MAP
        assert "asn_istrue" in BOOLEAN_VALUE_MAP
        assert "asn_isfalse" in BOOLEAN_VALUE_MAP
        assert "asn_isunknown" in BOOLEAN_VALUE_MAP

    def test_max_timestamp_length_reasonable(self):
        """Test that MAX_TIMESTAMP_STRING_LENGTH is reasonable."""
        assert MAX_TIMESTAMP_STRING_LENGTH >= 32  # ISO-8601 needs ~25 chars
        assert MAX_TIMESTAMP_STRING_LENGTH <= 128  # But not too large


class TestCatalogueLimits:
    """BMW's catalogue declares a range for some descriptors."""

    DESCRIPTOR = "vehicle.drivetrain.avgElectricRangeConsumption"

    def test_a_number_too_large_for_a_float_is_out_of_range(self):
        assert is_within_catalogue_limits(self.DESCRIPTOR, 10**400) is False

    def test_a_value_that_is_not_a_number_is_accepted(self):
        assert is_within_catalogue_limits(self.DESCRIPTOR, "n/a") is True


class TestRedactVinPayload:
    """Test redaction handles adversarial nested payloads without crashing."""

    def test_set_members_that_become_unhashable_are_safe(self):
        payload = {"vin": [{"a", "b"}]}
        result = utils.redact_vin_payload(payload)
        assert result["vin"][0] == ["a", "b"] or set(result["vin"][0]) == {"a", "b"}

    def test_frozenset_members_are_redacted_without_crashing(self):
        payload = {"vin": {frozenset({"A1B2C3D4E5F6G7H8"}), "A1B2C3D4E5F6G7H9"}}
        result = utils.redact_vin_payload(payload)
        assert isinstance(result, dict)
        assert "vin" in result


class TestRedactIdentifier:
    """Account identifiers such as the GCID are cut to their first four characters."""

    def test_a_gcid_keeps_only_its_start(self):
        assert utils.redact_identifier("01234567-89ab-cdef-0123-456789abcdef") == "0123****"

    def test_nothing_to_redact(self):
        assert utils.redact_identifier(None) == "<none>"
        assert utils.redact_identifier("") == "<none>"


class TestEscapeMarkdown:
    """A value from outside is shown as written by a Markdown renderer."""

    def test_a_plain_name_is_left_alone(self):
        assert utils.escape_markdown("i4 eDrive40") == "i4 eDrive40"

    def test_a_link_and_an_image_lose_their_syntax(self):
        escaped = utils.escape_markdown("[log in](https://example.invalid/) ![](https://example.invalid/p.png)")
        # No bracket, parenthesis, colon or dot is left without a backslash
        # before it, so neither the link syntax nor a bare address survives.
        assert not re.search(r"(?<!\\)[\[\]()!:.]", escaped)

    def test_html_is_escaped(self):
        assert utils.escape_markdown("<img src=x>") == "\\<img src\\=x\\>"

    def test_a_backslash_is_escaped_itself(self):
        assert utils.escape_markdown("a\\[b") == "a\\\\\\[b"

    def test_line_breaks_cannot_start_a_block(self):
        assert utils.escape_markdown("i4\n# Heading\n\n- item") == "i4 \\# Heading \\- item"

    def test_a_value_that_is_not_text(self):
        assert utils.escape_markdown(None) == "None"
        assert utils.escape_markdown(40) == "40"


class TestRedactLocation:
    """The position never reaches the logs."""

    def test_both_coordinates_are_hidden_and_the_rest_kept(self):
        payload = (
            '{"data": {"vehicle.cabin.infotainment.navigation.currentLocation.latitude": '
            '{"timestamp": "2026-11-21T08:00:00Z", "value": 48.137154}, '
            '"vehicle.cabin.infotainment.navigation.currentLocation.longitude": {"value": -11.5761}, '
            '"vehicle.cabin.infotainment.navigation.currentLocation.heading": {"value": 90}}}'
        )
        redacted = utils.redact_location_in_text(payload)
        assert "48.137154" not in redacted and "11.5761" not in redacted
        assert 'currentLocation.heading": {"value": 90}' in redacted
        assert '"timestamp": "2026-11-21T08:00:00Z"' in redacted

    def test_a_coordinate_written_as_text_is_hidden(self):
        """BMW's API sends every value as a string."""
        payload = (
            '{"telematicData":{"vehicle.cabin.infotainment.navigation.currentLocation.longitude":'
            '{"timestamp":"2026-11-21T08:00:00.000Z","unit":"degrees","value":"-9.498705"}}}'
        )
        redacted = utils.redact_location_in_text(payload)
        assert redacted == payload.replace("-9.498705", "<redacted>")
