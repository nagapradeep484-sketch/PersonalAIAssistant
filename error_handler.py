def handle_error(error):

    error_message = str(error)

    print("\nSomething went wrong.")

    print("Error:", error_message)

    return {
        "success": False,
        "error": error_message
    }