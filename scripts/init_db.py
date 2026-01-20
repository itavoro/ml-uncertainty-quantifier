from services.database.models import init_database
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Force recreate tables")
    
    args = parser.parse_args()
    
    print("Initializing database...")
    init_database()
    print("Database initialization complete")


if __name__ == "__main__":
    main()
