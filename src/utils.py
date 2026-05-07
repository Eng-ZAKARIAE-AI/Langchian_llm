from IPython.display import Markdown, display

def print_markdown(content):
    """
    Prints content as markdown. In a script, it just prints. 
    In a notebook, it would use display(Markdown(...)).
    """
    print(content)
