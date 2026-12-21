
import pytest

from planner import Task, Plan


def test_valid_plan():
    plan = Plan(
        main_goal="Build a Personal AI Assistant",
        tasks=[
            Task(
                task_id=1,
                title="Learn Python",
                description="Learn Python basics",
                priority="High",
                depends_on=[],
                expected_result="Understand Python"
            ),
            Task(
                task_id=2,
                title="Learn LangChain",
                description="Learn LangChain basics",
                priority="Medium",
                depends_on=[1],
                expected_result="Understand LangChain"
            )
        ]
    )

    assert plan.main_goal == "Build a Personal AI Assistant"
    assert len(plan.tasks) == 2


def test_duplicate_task_ids():
    with pytest.raises(ValueError):
        Plan(
            main_goal="Test duplicate IDs",
            tasks=[
                Task(
                    task_id=1,
                    title="Task 1",
                    description="First task",
                    priority="High",
                    depends_on=[],
                    expected_result="Result 1"
                ),
                Task(
                    task_id=1,
                    title="Task 2",
                    description="Second task",
                    priority="Low",
                    depends_on=[],
                    expected_result="Result 2"
                )
            ]
        )


def test_invalid_dependency():
    with pytest.raises(ValueError):
        Plan(
            main_goal="Test invalid dependency",
            tasks=[
                Task(
                    task_id=1,
                    title="Task 1",
                    description="First task",
                    priority="High",
                    depends_on=[5],
                    expected_result="Result 1"
                )
            ]
        )


def test_self_dependency():
    with pytest.raises(ValueError):
        Plan(
            main_goal="Test self dependency",
            tasks=[
                Task(
                    task_id=1,
                    title="Task 1",
                    description="First task",
                    priority="High",
                    depends_on=[1],
                    expected_result="Result 1"
                )
            ]
        )


def test_dependency_order():
    with pytest.raises(ValueError):
        Plan(
            main_goal="Test dependency order",
            tasks=[
                Task(
                    task_id=1,
                    title="Task 1",
                    description="First task",
                    priority="High",
                    depends_on=[2],
                    expected_result="Result 1"
                ),
                Task(
                    task_id=2,
                    title="Task 2",
                    description="Second task",
                    priority="Low",
                    depends_on=[],
                    expected_result="Result 2"
                )
            ]
        )
