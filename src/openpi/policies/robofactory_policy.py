import dataclasses


@dataclasses.dataclass(frozen=True)
class SingleArmOutputs:
    def __call__(self, data):
        return {**data, "actions": data["actions"][..., :8]}
