"""
Tests for migrated legacy modules now owned by retriever core.

These tests cover the legacy surfaces that were folded into retriever core:
- retriever.types.symbolic.skills (SkillSignature, GroundedSkill)
- retriever.types.symbolic (ObjectType, Predicate, Object, Variable, GroundAtom)
- retriever.flow.coordination (EventManager, FRP utilities)
"""

import pytest
import numpy as np


# =============================================================================
# Tests for retriever.types.symbolic.skills
# =============================================================================

class TestSkillTypes:
    """Tests for SkillSignature and GroundedSkill."""

    def test_skill_signature_creation(self):
        """Test basic SkillSignature creation."""
        from retriever.types.symbolic.skills import SkillSignature
        
        sig = SkillSignature(
            name="pick_up",
            template="pick up {object} from {location}"
        )
        
        assert sig.name == "pick_up"
        assert sig.parameters == ["object", "location"]
        assert str(sig) == "pick_up(object, location)"

    def test_skill_signature_no_params(self):
        """Test SkillSignature with no parameters."""
        from retriever.types.symbolic.skills import SkillSignature
        
        sig = SkillSignature(name="stop", template="stop moving")
        assert sig.parameters == []
        assert str(sig) == "stop()"

    def test_grounded_skill_creation(self):
        """Test GroundedSkill creation and validation."""
        from retriever.types.symbolic.skills import SkillSignature, GroundedSkill
        
        sig = SkillSignature(
            name="put_on",
            template="put {target} on {destination}"
        )
        
        grounded = GroundedSkill(
            signature=sig,
            grounded_params={"target": "red_cup_0", "destination": "table_1"}
        )
        
        assert str(grounded) == "put_on(target=red_cup_0, destination=table_1)"

    def test_grounded_skill_param_mismatch(self):
        """Test that GroundedSkill raises error on param mismatch."""
        from retriever.types.symbolic.skills import SkillSignature, GroundedSkill
        
        sig = SkillSignature(name="pick", template="pick {object}")
        
        with pytest.raises(ValueError, match="Mismatch between parameters"):
            GroundedSkill(signature=sig, grounded_params={"wrong_param": "obj1"})

    def test_grounded_skill_validate_grounding(self):
        """Test validate_grounding method."""
        from retriever.types.symbolic.skills import SkillSignature, GroundedSkill
        
        sig = SkillSignature(name="move", template="move to {location}")
        grounded = GroundedSkill(signature=sig, grounded_params={"location": "waypoint_1"})
        
        # Should pass with valid perception
        grounded.validate_grounding({"waypoint_1": "position"})
        
        # Should raise with missing object
        with pytest.raises(ValueError, match="not found"):
            grounded.validate_grounding({"waypoint_2": "position"})


# =============================================================================
# Tests for retriever.types.symbolic
# =============================================================================

class TestSymbolicTypes:
    """Tests for PDDL-style symbolic types."""

    def test_type_creation(self):
        """Test ObjectType creation and hierarchy."""
        from retriever.types.symbolic import ObjectType
        
        thing = ObjectType("thing")
        container = ObjectType("container", parent=thing)
        cup = ObjectType("cup", parent=container)
        
        assert thing.name == "thing"
        assert container.parent == thing
        assert cup.parent == container
        
        # Test ancestor chain
        ancestors = cup.get_ancestors()
        assert thing in ancestors
        assert container in ancestors
        assert cup in ancestors

    def test_object_and_variable(self):
        """Test Object and Variable creation."""
        from retriever.types.symbolic import ObjectType, Object, Variable
        
        cup_type = ObjectType("cup")
        
        # Create object (no ? prefix)
        obj = cup_type("red_cup_0")
        assert isinstance(obj, Object)
        assert obj.name == "red_cup_0"
        assert obj.type == cup_type
        
        # Create variable (? prefix)
        var = cup_type("?x")
        assert isinstance(var, Variable)
        assert var.name == "?x"

    def test_predicate_and_atom(self):
        """Test Predicate and Atom creation."""
        from retriever.types.symbolic import ObjectType, Predicate, State, GroundAtom
        
        cup_type = ObjectType("cup")
        table_type = ObjectType("table")
        
        # Define predicate
        on_predicate = Predicate(
            name="on",
            types=[cup_type, table_type],
            _classifier=lambda state, objs: True  # Simplified
        )
        
        assert on_predicate.arity == 2
        
        # Create ground atom
        cup = cup_type("cup_0")
        table = table_type("table_0")
        atom = on_predicate([cup, table])
        
        assert isinstance(atom, GroundAtom)
        assert str(atom) == "on(cup_0:cup, table_0:table)"

    def test_state_and_predicate_holds(self):
        """Test State and predicate evaluation."""
        from retriever.types.symbolic import ObjectType, Predicate, State, Object
        
        obj_type = ObjectType("object", feature_names=["x", "y"])
        
        def is_at_origin(state: State, objects):
            obj = objects[0]
            features = state[obj]
            return features[0] == 0 and features[1] == 0
        
        at_origin = Predicate(
            name="at_origin",
            types=[obj_type],
            _classifier=is_at_origin
        )
        
        obj = obj_type("test_obj")
        state = State(data={obj: np.array([0.0, 0.0])})
        
        assert at_origin.holds(state, [obj])


# =============================================================================
# Tests for retriever.flow.coordination (FRP Utilities)
# =============================================================================

class TestFRPUtilities:
    """Tests for FRP utility functions."""

    def test_constant_behavior(self):
        """Test constant_behavior creates a constant value behavior."""
        from retriever.flow.types import Behavior
        
        behavior = Behavior.constant(42)
        
        assert behavior.at(0.0) == 42
        assert behavior.at(100.0) == 42

    def test_time_behavior(self):
        """Test time_behavior returns the requested time."""
        from retriever.flow.types import Behavior
        
        behavior = Behavior.time()
        
        assert behavior.at(1.0) == 1.0
        assert behavior.at(99.5) == 99.5

    def test_empty_event_stream(self):
        """Test empty_event_stream creates empty stream."""
        from retriever.flow.types import EventStream
        
        stream = EventStream.empty()
        events = stream.events()
        
        assert events == []

    def test_single_event(self):
        """Test single_event creates stream with one event."""
        from retriever.flow.types import EventStream
        
        stream = EventStream.single(1.5, "test_value")
        events = stream.events()
        
        assert len(events) == 1
        assert events[0] == (1.5, "test_value")

    def test_event_manager_handler_registration(self):
        """Test EventManager handler registration."""
        from retriever.flow.types import EventManager
        
        manager = EventManager()
        handled_events = []
        
        def handler(value, timestamp):
            handled_events.append((value, timestamp))
        
        manager.add_event_handler("obstacle_detected", handler)
        
        assert "obstacle_detected" in manager.event_handlers
        assert len(manager.event_handlers["obstacle_detected"]) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
