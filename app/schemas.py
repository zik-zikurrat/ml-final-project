"""Request and response models of the API. Pydantic checks every request before the model sees it.

A request that breaks a rule (wrong number of hours, a negative or missing count, all zeros) is rejected by
FastAPI with HTTP 422 and a message that says which rule failed.
"""
from typing import Annotated

from pydantic import BaseModel, Field, field_validator

HOURS_PER_DAY = 24

# one hour's pickups: a finite number >= 0 (NaN and infinity are refused)
PickupCount = Annotated[float, Field(ge=0, allow_inf_nan=False)]
# exactly 24 of them, for the hours 00:00-00:59, 01:00-01:59, ..., 23:00-23:59
HourlyCounts = Annotated[list[PickupCount], Field(min_length=HOURS_PER_DAY, max_length=HOURS_PER_DAY)]

# Crown Heights North (Brooklyn, TLC zone 61): its 2024 pickups per hour, summed over weekdays and weekend days
EXAMPLE_PROFILE = {
    "weekday": [226, 129, 75, 69, 370, 1072, 1563, 1867, 2094, 1649, 1256, 1199,
                1215, 1166, 1137, 924, 753, 749, 724, 583, 391, 294, 333, 360],
    "weekend": [339, 145, 69, 84, 147, 158, 299, 312, 378, 496, 486, 457,
                467, 503, 475, 405, 284, 331, 329, 382, 337, 263, 303, 412],
}


class ZoneProfile(BaseModel):
    """Taxi pickups of one zone in each hour of the day: one list for weekdays and one for weekend days.

    Any period works (a week, a month, a year) because the API only uses the shape of the day: it divides each
    list by its own total, exactly like the training data.
    """

    model_config = {"json_schema_extra": {"examples": [EXAMPLE_PROFILE]}}

    weekday: HourlyCounts = Field(description="24 pickup counts for weekdays, hour 0 to hour 23")
    weekend: HourlyCounts = Field(description="24 pickup counts for Saturdays and Sundays, hour 0 to hour 23")

    @field_validator("weekday", "weekend")
    @classmethod
    def not_all_zero(cls, counts: list[float]) -> list[float]:
        """A list of zeros has no shape (and dividing by its total of 0 is impossible)."""
        if sum(counts) == 0:
            raise ValueError("all 24 counts are zero; at least one hour must have pickups")
        return counts


class Prediction(BaseModel):
    """The mobility type of the zone and how close the profile is to each type."""

    mobility_type_id: int = Field(description="cluster id: 0, 1 or 2")
    mobility_type: str = Field(description="plain name of the type, e.g. 'Morning commuter'")
    distances: dict[str, float] = Field(
        description="distance from the profile to the centre of each type (standardised units); smallest wins")
    unusual_profile: bool = Field(
        description="true if the profile is farther from its nearest centre than any zone used in training")
    model_version: str


class Health(BaseModel):
    status: str
    model_version: str
    mobility_types: list[str]
