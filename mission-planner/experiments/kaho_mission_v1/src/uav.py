"""Physical aircraft identities and permitted state transitions."""
from dataclasses import dataclass, field
from enum import Enum

from battery import Pack
from cells import Point
from routes import Operation


class State(str,Enum):
    AVAILABLE = "AVAILABLE"
    DEPLOYING = "DEPLOYING"
    SURVEYING = "SURVEYING"
    HANDOFF_PENDING = "HANDOFF_PENDING"
    RETURNING = "RETURNING"
    BATTERY_SERVICE = "BATTERY_SERVICE"
    READY_FOR_REDEPLOYMENT = "READY_FOR_REDEPLOYMENT"


READY = {State.AVAILABLE,State.READY_FOR_REDEPLOYMENT}
ALLOWED = {
    State.AVAILABLE:{State.DEPLOYING},
    State.READY_FOR_REDEPLOYMENT:{State.DEPLOYING},
    State.DEPLOYING:{State.SURVEYING,State.RETURNING},
    State.SURVEYING:{State.HANDOFF_PENDING,State.RETURNING},
    State.HANDOFF_PENDING:{State.RETURNING},
    State.RETURNING:{State.BATTERY_SERVICE},
    State.BATTERY_SERVICE:{State.READY_FOR_REDEPLOYMENT},
}


@dataclass(slots=True)
class Vehicle:
    id: int
    point: Point
    pack: Pack
    initial_j: float
    state: State = State.AVAILABLE
    grid: int | None = None
    route_cursor: int | None = None
    sortie: int = 0
    current_route: tuple = ()
    done_cells: set = field(default_factory=set)
    remaining_wu: float = 0.
    survey_s: float = 0.
    travel_s: float = 0.
    used_j: float = 0.
    available_s: float = 0.
    operation: Operation | None = None
    preparation: tuple = ()

    def change(self,new):
        if self.operation is not None or new not in ALLOWED[self.state]:
            raise ValueError(f"Illegal state change for UAV {self.id}: {self.state} → {new}")
        self.state = new
