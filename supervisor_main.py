
from agents.supervisor import run_supervisor


def main():

    print("\n====================================")
    print(" PERSONAL AI ASSISTANT")
    print(" SUPERVISOR MODE")
    print("====================================")

    print("\nAvailable Agents:")
    print("- Assistant Agent")
    print("- Research Agent")
    print("- Planning Agent")
    print("- PDF RAG Agent")

    print("\nType 'exit' to stop.")

    while True:

        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print("\nAssistant stopped.")
            break

        try:

            response = run_supervisor(user_input)

            print("\nAI:", response)

        except Exception as error:

            print("\nAssistant Error:", error)


if __name__ == "__main__":
    main()
