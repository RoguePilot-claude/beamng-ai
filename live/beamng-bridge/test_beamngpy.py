"""BeamNGpy backend against autospecs of the real library classes. Skipped without beamngpy."""

from unittest import mock

import pytest

pytest.importorskip("beamngpy")

import beamng_bridge as bb
from beamngpy import BeamNGpy, Vehicle
from beamngpy.api.beamng import ControlApi, ScenarioApi, SettingsApi, VehiclesApi
from bridge_contract import BridgeContract
from fake_car import FakeBridge, FakeCar


def mocked_game(car):
    bng = mock.create_autospec(BeamNGpy, instance=True)
    for name, cls in (("control", ControlApi), ("scenario", ScenarioApi),
                      ("settings", SettingsApi), ("vehicles", VehiclesApi)):
        setattr(bng, name, mock.create_autospec(cls, instance=True))
    bng._message = mock.Mock(return_value="levels/smallgrid/scenarios/x.json")
    bng.vehicles.get_available.return_value = {
        "etk800": {"configurations": {"r": {"Drivetrain": "RWD"}}}}
    bng.control.step.side_effect = lambda n, wait=True: car.advance(n / 60)

    def teleport(*a, **k):
        car.x = car.y = car.psi = car.v = 0.0

    bng.vehicles.teleport.side_effect = teleport
    bng.scenario.get_road_network.return_value = FakeBridge().road_network()

    def fake_vehicle(*a, **k):
        real = Vehicle(*a, **k)  # validates the constructor arguments
        v = mock.create_autospec(real, instance=True)
        v.vid, v.model, v.options, v.extensions = real.vid, real.model, real.options, None
        v.connection = None
        v.sensors = car.sensors
        v.sensors.attach = mock.Mock()
        for name in ("control", "queue_lua_command", "get_center_of_gravity",
                     "get_mass_properties"):
            getattr(v, name).side_effect = getattr(car, name)
        return v

    return bng, fake_vehicle


class TestBeamngpyContract(BridgeContract):
    @pytest.fixture(autouse=True)
    def patches(self):
        with mock.patch.object(bb, "Vehicle") as vehicle_class:
            self.vehicle_class = vehicle_class
            yield

    def make_bridge(self):
        bng, self.vehicle_class.side_effect = mocked_game(FakeCar())
        return bb.Bridge(bng)


def test_connect():
    bng, fake_vehicle = mocked_game(FakeCar())
    with mock.patch.object(bb, "_open", return_value=bng), \
         mock.patch.object(bb, "Vehicle", side_effect=fake_vehicle):
        b = bb.connect("home")
    assert b.deterministic and b.config == "vehicles/etk800/r.pc"
    assert b.delta_source == "measured"
