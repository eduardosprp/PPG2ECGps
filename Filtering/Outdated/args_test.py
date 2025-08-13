import sys

def main():
    # Print all arguments (including script name)
    print("All arguments:", sys.argv)
    
    # Example: Expecting two arguments (e.g., `python script.py input.txt output.txt`)
    if len(sys.argv) != 3:
        print("Usage: python script.py <input_file> <output_file>")
        sys.exit(1)  # Exit with error code
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    print(f"Input: {input_file}, Output: {output_file}")

if __name__ == "__main__":
    main()