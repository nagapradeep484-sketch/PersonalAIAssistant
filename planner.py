
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from pydantic import BaseModel, Field, model_validator
from typing import Literal
from dotenv import load_dotenv
import os

load_dotenv()


# 1. Define individual tasks
class Task(BaseModel):

    task_id: int = Field(description="Unique task ID")

    title: str = Field(description="Task title")

    description: str = Field(description="Task description")

    priority: Literal["High", "Medium", "Low"] = Field(
        description="Task priority"
    )

    depends_on: list[int] = Field(
        description="IDs of prerequisite tasks. Empty list if none"
    )

    expected_result: str = Field(
        description="Expected result of the task"
    )


# 2. Define complete execution plan
class Plan(BaseModel):

    main_goal: str = Field(description="Main objective")

    tasks: list[Task] = Field(
        description="Tasks in execution order"
    )

    @model_validator(mode="after")
    def validate_dependencies(self):

        task_ids = [task.task_id for task in self.tasks]

        if len(task_ids) != len(set(task_ids)):
            raise ValueError("Duplicate task IDs found")

        completed_tasks = set()

        for task in self.tasks:

            for dependency in task.depends_on:

                if dependency not in task_ids:
                    raise ValueError(
                        f"Task {task.task_id} has invalid dependency {dependency}"
                    )

                if dependency == task.task_id:
                    raise ValueError("A task cannot depend on itself")

                if dependency not in completed_tasks:
                    raise ValueError(
                        f"Dependency {dependency} must appear before "
                        f"task {task.task_id}"
                    )

            completed_tasks.add(task.task_id)

        return self


# 3. Initialize Groq
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.2
)


# 4. Structured output parser
parser = PydanticOutputParser(
    pydantic_object=Plan
)


# 5. Planning prompt
planner_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are an advanced Planning Agent.

        Convert complex user goals into structured execution plans.

        Follow these rules:

        1. Identify the main goal.
        2. Divide it into smaller actionable tasks.
        3. Assign unique task IDs starting from 1.
        4. Assign priority: High, Medium, or Low.
        5. Identify prerequisite tasks.
        6. Use depends_on to specify prerequisite task IDs.
        7. Use an empty list when a task has no dependencies.
        8. Arrange tasks so dependencies always appear first.
        9. Avoid circular dependencies.
        10. Explain the expected result of every task.

        Priority guidelines:

        High: Essential tasks.
        Medium: Important supporting tasks.
        Low: Optional improvements.

        Return only the requested structured format.

        {format_instructions}
        """
    ),

    ("human", "{user_request}")

])


# 6. Create Planning Agent
planner = (
    planner_prompt
    | llm
    | parser
)


# 7. Generate execution plan
def create_plan(user_request: str):

    response = planner.invoke({
        "user_request": user_request,
        "format_instructions": parser.get_format_instructions()
    })

    return response


# 8. Display execution plan
def display_plan(plan):

    print("\nMAIN GOAL:")
    print(plan.main_goal)

    print("\nEXECUTION PLAN")
    print("=" * 50)

    for task in plan.tasks:

        print(f"\nTask ID: {task.task_id}")
        print(f"Title: {task.title}")
        print(f"Description: {task.description}")
        print(f"Priority: {task.priority}")
        print(f"Dependencies: {task.depends_on}")
        print(f"Expected Result: {task.expected_result}")

        print("-" * 50)


# 9. Run agent
if __name__ == "__main__":

    request = input("\nEnter your goal: ")

    print("\nPlanning Agent is generating your plan...")

    try:

        plan = create_plan(request)

        display_plan(plan)

        print("\nPlan generated and validated successfully!")

    except Exception as e:

        print("\nPlanning Agent Error:")
        print(e)
