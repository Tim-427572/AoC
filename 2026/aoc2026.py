"""
Advent of Code.

Never did spend the time to work out how to get oAuth to work so this code expects you to
manually copy over your session cookie value.
Using a web browser inspect the cookies when logged into the Advent of Code website.
Copy the value from the "session" cookie into a text file called "session.txt"
"""  # noqa: CPY001

import copy
# import cpmpy as cp
# import curses  # pip install windows-curses
import functools
import inspect
import itertools
import logging
import math
import re
import sys
import time
import socket
from argparse import ArgumentParser
from collections import defaultdict, Counter
from os import path
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import requests  # type: ignore[import-untyped]
import dill
# from shapely import geometry

# Constants
_NAME = Path(__file__).stem
_CODE_PATH = Path(__file__).parent

_OFFLINE = False

# Create and configure logger
logging.basicConfig(level=logging.INFO,
                    format="%(message)s",
                    handlers=[logging.FileHandler(filename=f"{_NAME}.log", mode="a"),
                              logging.StreamHandler()])
log = logging.getLogger()
# log.propagate = False


def _check_internet(host="8.8.8.8", port=853, timeout=2):
    """
    Attempt to check for the firewall by connecting to Google's DNS.

    Args:
        host (str): A DNS server IP address, defaults to 8.8.8.8
        port (int): A port number, defaults to 53.
        timeout (int): A timeout value, defaults to 2.

    Returns:
        bool: True if DNS ping succeeds.
    """
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True  # noqa: TRY300
    except socket.error:  # noqa: UP024
        return False


def _pull_puzzle_input(day, separator, cast=None):
    """
    Pull the puzzle data from the AOC website.

    Args:
        day (int, str): the AoC day puzzle input to fetch or an example puzzle string
        separator (str, None): A string separator to pass into str.split when consuming the puzzle data.
            None = Don't attempt to split the puzzle input.
            "" or False = Split puzzle input into characters.
        cast (None, type): A Python function often a type cast (int, str, lambda) to be run against each data element.

    Returns:
        tuple of the puzzle data, or the raw puzzle data if separator is None.

    Raises:
        Exception: if session file does not exist.
    """
    data = ""
    if _OFFLINE:
        with Path.open(_CODE_PATH.joinpath(f"day{day}.txt")) as file_handler:
            data = file_handler.read()
    elif isinstance(day, str):  # An example string
        data = day
    else:
        if not path.exists(_CODE_PATH.parent.joinpath("session.txt")):  # noqa: PTH110
            err_str = f"Using the web browser get the session cookie value\nand put it as a string in {_CODE_PATH.parent}\\session.txt"
            raise Exception(err_str)  # noqa: W605, EM103, TRY002
        with Path.open(_CODE_PATH.parent.joinpath("session.txt"), "r") as session_file:
            session = session_file.read()
        # Check to see if behind the firewall.
        if _check_internet():  # noqa: SIM108
            proxy_dict = {}
        else:
            proxy_dict = {"http": "proxy-dmz.intel.com:911",
                          "https": "proxy-dmz.intel.com:912"}
        header = {"Cookie": "session={:s}".format(session.rstrip("\n"))}
        with requests.Session() as session:
            resp = session.get("https://adventofcode.com/{}/day/{}/input".format(_CODE_PATH.stem, day), headers = header, proxies = proxy_dict)  # noqa: E251, UP032
            _ = resp.text.strip("\n")
            if resp.ok:
                data = resp.text
            else:
                log.info("Warning website error")
                return ()
    if separator is None:
        data_list = data
    elif not separator:
        data_list = list(data.strip("\n"))
    else:
        data_list = data.split(separator)
    if isinstance(data_list, list) and data_list[-1] == "":  # noqa: PLC1901
        data_list.pop(-1)
    if cast is not None:
        data_list = [cast(x) for x in data_list]
    return data_list if separator is None else tuple(data_list)


# Cache the data in a pickle file.
def get_input(day, separator, cast=None, override=False):
    """
    Fetch the daily puzzle information.

    If the puzzle data does not exist it attempts to pull it from the website.
    Caches the puzzle data into a pickle file so that re-runs don't have the performance
    penalty of fetching from the Advent Of Code website.

    Params:
        day (int, str): the AoC day puzzle input to fetch or a string of the puzzle example.
        separator (str | False | None): A string separator to pass into str.split when consuming the puzzle data.
            None = Don't attempt to split the puzzle input.
            False or "" = Split puzzle input into characters.
        cast (type, None): A Python function often a type cast (int, str, lambda) to be run against each data element.
        override (bool): True to re-download the puzzle input.

    Returns:
        tuple containing the puzzle data
    """
    if path.exists(_CODE_PATH.joinpath("input.d")):  # noqa: UP032, PTH110, SIM108
        with Path.open(_CODE_PATH.joinpath("input.d"), "rb") as input_file:
            puzzle_dict = dill.load(input_file)
    else:  # No dill pickle file, will need to make a new one.
        puzzle_dict = {}

    puzzle_input = puzzle_dict.get(day)

    if puzzle_input is None or override is True:
        puzzle_input = _pull_puzzle_input(day, separator, cast)
        if isinstance(day, int):  # only save the full puzzle data to the pickle file.
            puzzle_dict[day] = puzzle_input
            with Path.open(_CODE_PATH.joinpath("input.d"), "wb") as input_file:
                dill.dump(puzzle_dict, input_file)
    return puzzle_input


def get_np_input(day, separator, cast=None, splitter=None, dtype=None, override=False):
    """
    Wrap get_input and cast the allow casting the data type too.

    This function returns a numpy array instead of the tuple array that get_input does.

    Params:
        day (int, str): the AoC day puzzle input to fetch or a string of the puzzle example.
        separator (str): A string separator to pass into str.split when consuming the puzzle data.
        cast (type, None): A Python function often a type cast (int, str, lambda) to be run against each data element.
        splitter (function, None): A splitter function to be called on the input data.
        dtype (str, None): The data type hint for numpy.
        override (bool): True to re-download the puzzle input.

    Returns:
        Numpy array
    """
    day_input = get_input(day, separator, cast, override)
    if splitter is None:
        return np.array(day_input, dtype=dtype)
    temp = [splitter(x) for x in day_input]
    return np.array(temp, dtype=dtype)


def print_np(array, separator=""):
    """Small script to print a numpy array to the console visually similar to the puzzles in AoC."""
    if array.dtype == np.dtype("<U1"):
        for row in array:
            log.info("".join(row))
    else:
        for row in array:
            log.info(np.array2string(row, separator=separator, max_line_width=600)[1:-1])


class PointObject:
    """
    A point object to use with 2D arrays where y/row is the first index and x/column is the second.

    Useful when you want to turn the 2D map into a graph.
    """

    def __init__(self, y, x, shape=None, empty_shape=".", direction=None):
        """Set up the initial values."""
        self.x = x
        self.y = y
        self.contains = shape
        self.is_empty = self.contains == empty_shape
        self.direction = direction
        self.up = None
        self.down = None
        self.left = None
        self.right = None
        self.up_right = None
        self.up_left = None
        self.down_right = None
        self.down_left = None

    def move(self, direction=None, steps=1):
        """Move the point object."""
        direction = self.direction if direction is None else direction
        if direction in {"u", "n", "up", "north"}:
            self.y -= steps
        if direction in {"d", "s", "down", "south"}:
            self.y += steps
        if direction in {"r", "e", "right", "east"}:
            self.x += steps
        if direction in {"l", "w", "left", "west"}:
            self.x -= steps
        if direction in {"ur", "ne", "up_right", "north_east"}:
            self.y -= steps
            self.x += steps
        if direction in {"ul", "nw", "up_left", "north_west"}:
            self.y -= steps
            self.x -= steps
        if direction in {"dr", "se", "down_right", "south_east"}:
            self.y += steps
            self.x += steps
        if direction in {"dl", "sw", "down_left", "south_west"}:
            self.y += steps
            self.x -= steps

    def position(self):
        """Return position tuple."""
        return (self.y, self.x)

    def p(self):
        """Return position tuple."""
        return (self.y, self.x)

    def show(self):
        """Display internal state."""
        log.info(f"({self.y},{self.x}) {self.contains}")
        if self.direction:
            log.info(f"direction: {self.direction}")
        if self.up:
            log.info(f"up: ({self.up[0].y}, {self.up[0].x}) {self.up[1]}")
        if self.down:
            log.info(f"down: ({self.down[0].y}, {self.down[0].x}) {self.down[1]}")
        if self.left:
            log.info(f"left: ({self.left[0].y}, {self.left[0].x}) {self.left[1]}")
        if self.right:
            log.info(f"right: ({self.right[0].y}, {self.right[0].x}) {self.right[1]}")


# A thing that isn't really a tuple which makes tracking 2D points easier.
class Coordinate(tuple):  # noqa: SLOT001
    """
    Like a tuple but not.

    Used to store 2D position but still allow hashing and (x,y) notation which I like.
    """

    def __new__(cls, *values):  # noqa: W291, E301
        """Create a coordinate from an iterable or positional values."""
        return super().__new__(cls, values[0] if len(values) == 1 else values)
    def __abs__(self):
        """Return absolute value for each part."""
        return Coordinate(abs(x) for x in self)
    def __mul__(self, other):  # noqa: W291, E301
        """Multiply a scaler with this coordinate."""  # noqa: DOC201
        return Coordinate(x * other for x in self)
    def __neg__(self):  # noqa: W291, E301
        """Turn the coordinate negative."""  # noqa: DOC201
        return Coordinate(-1 * x for x in self)
    def __add__(self, other):  # noqa: W291, E301
        """Add two coordinates or a coordinate and a tuple."""  # noqa: DOC201
        return Coordinate(x + y for x, y in zip(self, other, strict=True))
    def __sub__(self, other):  # noqa: W291, E301
        """Subtract one coordinate from another."""  # noqa: DOC201
        return Coordinate(x - y for x, y in zip(self, other, strict=True))
    def __lt__(self, other):  # noqa: W291, E301
        """Use to test if coordinate in 2D array."""  # noqa: DOC201
        return all(x < y for x, y in zip(self, other, strict=True))
    def __le__(self, other):  # noqa: W291, E301
        """Use to test if coordinate in 2D array."""  # noqa: DOC201
        return all(x <= y for x, y in zip(self, other, strict=True))
    def __gt__(self, other):  # noqa: W291, E301
        """Use to test if coordinate in 2D array."""  # noqa: DOC201
        return all(x > y for x, y, in zip(self, other, strict=True))
    def __ge__(self, other):  # noqa: W291, E301
        """Use to test if coordinate in 2D array."""  # noqa: DOC201
        return all(x >= y for x, y, in zip(self, other, strict=True))
    def __setitem__(self, key, value):  # noqa: W291, E301
        """Ok, look it really isn't a tuple."""  # noqa: DOC201
        self_list = list(self)
        self_list[key] = value
        return Coordinate(tuple(self_list))
    def manhattan_dist(self, other):  # noqa: W291, E301
        """Calculate the manhattan distance between this coordinate and another."""  # noqa: DOC201
        return Coordinate(abs(x - y) for x, y in zip(self, other, strict=True))
    def euclidean_dist(self, other):  # noqa: W291, E301
        """Calculate the euclidean distance between this coordinate and anotehr."""  # noqa: DOC201
        return math.sqrt(sum((x - y)**2 for x, y in zip(self, other, strict=True)))


# Dictionary to make walking the 2D maps easier.
move_dict = {"u": (-1, 0), "n": (-1, 0), "up": (-1, 0), "north": (-1, 0), "^": (-1, 0),
             "d": (1, 0), "s": (1, 0), "down": (1, 0), "south": (1, 0), "v": (1, 0),
             "r": (0, 1), "e": (0, 1), "right": (0, 1), "east": (0, 1), ">": (0, 1),
             "l": (0, -1), "w": (0, -1), "left": (0, -1), "west": (0, -1), "<": (0, -1),
             "ur": (-1, 1), "ne": (-1, 1), "up-right": (-1, 1), "north-east": (-1, 1),
             "dr": (1, 1), "se": (1, 1), "down-right": (1, 1), "south-east": (1, 1),
             "ul": (-1, -1), "nw": (-1, -1), "up-left": (-1, -1), "north-west": (-1, -1),
             "dl": (1, -1), "sw": (1, -1), "down-left": (1, -1), "south-west": (1, -1)}

_right = {"r": "d", "e": "s", "right": "down", "east": "south",
          "l": "u", "w": "n", "left": "up", "west": "north",
          "u": "r", "n": "e", "up": "right", "north": "east",
          "d": "l", "s": "w", "down": "left", "south": "west"}

_left = {"r": "u", "e": "n", "right": "up", "east": "north",
         "l": "d", "w": "s", "left": "down", "west": "south",
          "u": "l", "n": "w", "up": "left", "north": "west",
          "d": "r", "s": "e", "down": "right", "south": "east"}

_reverse = {"r": "l", "e": "w", "right": "left", "east": "west",
            "l": "r", "w": "e", "left": "right", "west": "east",
            "u": "d", "n": "s", "up": "down", "north": "south",
            "d": "u", "s": "n", "down": "up", "south": "north"}

turn_dict = {"r": _right, "right": _right, "cw": _right, "clockwise": _right,
             "l": _left, "left": _left, "ccw": _left, "counterclockwise": _left}


def dfs(graph, node):  # Example function for DFS
    """DFS search."""
    visited = set()
    if node not in visited:
        log.info(node)
        visited.add(node)
        for neighbor in graph[node]:
            dfs(graph, neighbor)


def bfs(graph, node):  # Example function for BFS
    """BFS search."""
    this_node = None
    visited = set()
    queue = [node]

    while queue:          # Creating loop to visit each node
        this_node = queue.pop(0)
        log.info(this_node)

    for neighbor in graph[this_node]:
        if neighbor not in visited:
            visited.add(neighbor)
            queue.append(neighbor)


def day1(example=False, override=False, **kwargs):
    """Container ID sort."""
    _ = kwargs
    day: int | str = int(inspect.currentframe().f_code.co_name.split("_")[0].strip("day"))  # type: ignore[union-attr]
    if example:
        day = """57\n57\n55\n57\n76\n78\n57\n45\n43\n78\n43\n76\n43\n78\n57\n45\n57\n76\n43\n43\n76"""
    p = get_input(day=day, separator="\n", cast=None, override=override)
    count_dict = Counter(p)
    id_freq = sorted(count_dict, key=count_dict.get, reverse=True)
    log.debug(count_dict)
    log.debug(id_freq)
    log.info("Part 1: %d", math.prod(map(int, id_freq[:3])))
    log.info("Part 2: %d", math.prod(map(int, id_freq[-3:])))


def day2(example=False, override=False, **kwargs):
    """Robot color path."""
    _ = kwargs
    day: int | str = int(inspect.currentframe().f_code.co_name.split("_")[0].strip("day"))  # type: ignore[union-attr]
    if example:
        day = """roygbvroygbvroygbvroygbvroygbvroygbvroygbvroygbv"""
        day = "groovyyoyo"
    p = ("r", *get_input(day=day, separator="", cast=None, override=override))  # pyright: ignore[reportOperatorIssue]

    log.debug(p)
    graph = nx.DiGraph()
    for first, second in itertools.pairwise("roygbvr"):
        graph.add_edge(first, second)
    distance = 0
    for start, end in itertools.pairwise(p):
        length = nx.shortest_path_length(graph, source=start, target=end)
        distance += length if length != 0 else 6
    p = sorted(p, key="oygbvr".index, reverse=True)
    distance2 = 0
    for start, end in itertools.pairwise(p):
        length = nx.shortest_path_length(graph, source=start, target=end)
        distance2 += length if length != 0 else 6
    log.info("Part 1: %d", distance)
    log.info("Part 2: %d", distance2)


def day102(example=False, override=False, **kwargs):
    """Robot color path."""
    _ = kwargs
    day: int | str = int(inspect.currentframe().f_code.co_name.split("_")[0].strip("day"))  # type: ignore[union-attr]
    if example:
        day = "obbvb"
        day = "roygbv"
        day = "vvvvvv"
        day = "groovyyoyo"
    else:
        day = 2
    p = ("r", *get_input(day=day, separator="", cast=None, override=override))  # pyright: ignore[reportOperatorIssue]
    log.debug(p)
    # Calculate color pair distances.
    colors = "roygbv"
    distance = {x: (colors.index(x[1]) - colors.index(x[0]) - 1) % 6 + 1 for x in itertools.permutations(colors, 2)}
    distance.update({(x, x): 6 for x in colors})
    log.debug(distance)
    pairs = Counter(itertools.pairwise(p))
    distance1 = sum(distance[x] * y for x, y in pairs.items())
    p = sorted(p, key="oygbvr".index, reverse=True)
    pairs = Counter(itertools.pairwise(p))
    distance2 = sum(distance[x] * y for x, y in pairs.items())
    log.info("Part 1: %d", distance1)
    log.info("Part 2: %d", distance2)


def day3(example=False, override=False, **kwargs):
    """Stupid trees, what even is a square."""
    _ = kwargs
    day: int | str = int(inspect.currentframe().f_code.co_name.split("_")[0].strip("day"))  # type: ignore[union-attr]
    if example:
        day = """#######\n#######\n#######\n#######\n#######\n#######\n#######"""
    p = get_np_input(day=day, separator="\n", cast=None, splitter=list, dtype=str, override=override)
    trees = np.argwhere(p == "#").tolist()
    found = []
    p1 = p2 = 0
    for tree in trees:
        for other_tree in trees:
            if tree == other_tree:
                continue
            dx = other_tree[1] - tree[1]
            dy = other_tree[0] - tree[0]
            if dx < 0 or dy > 0:
                continue
            down = [tree[0] + dx, tree[1] - dy]
            diag = [other_tree[0] + dx, other_tree[1] - dy]
            if down in trees and diag in trees:
                square = set(map(tuple, [tree, other_tree, down, diag]))
                if square not in found:
                    p2 += 1
                    if dx == 0 or dy == 0:
                        p1 += 1
                    found.append(square)
    log.info("Part 1: %s", p1)
    log.info("Part 2: %s", p2)


def day4_brute(example=False, override=False, **kwargs):
    """
    Barcode madness.

    This did not work at all on part 2, even the example gets too slow.
    """
    _ = kwargs
    day: int | str = int(inspect.currentframe().f_code.co_name.split("_")[0].strip("day"))  # type: ignore[union-attr]
    if example:
        day = """rro??\n?g ?g???\n??r?????\n??g?\n??\nyy?v?o ???v b?g??\n?y??v?or ????r?o ??\n?????\n?r??v?r"""
    p = get_input(day=day, separator="\n", cast=None, override=override)
    p1 = p2 = 0
    match = False
    if kwargs.get("part") == "2":
        p = ["".join(p)]
    for barcode in p:
        colors = set(barcode)
        colors.discard("?")
        if not colors or len(colors) == 1:
            log.info("%s 1", barcode)
            p1 += 1
            continue
        if len(colors) == len(barcode):
            log.info("%s %d", barcode, len(colors))
            p1 += len(colors)
            continue
        for size in range(len(colors), len(barcode) + 1):
            log.info(size)
            for instruction in itertools.product(colors, repeat=size):
                log.debug(instruction)
                test = instruction * ((len(barcode) // size) + 1)
                match = False
                for i, x in enumerate(barcode):
                    if x != "?" and x != test[i]:
                        break
                else:
                    match = True
                if match:
                    log.info("%s %s %d", barcode, "".join(instruction), size)
                    # _ = input()
                    p1 += size
                    break
            if match:
                break
        else:
            log.info("%s problem", barcode)
            _ = input()
    log.info("Part 1: %s", p1)
    log.info("Part 2: %s", p2)


def day4(example=False, override=False, **kwargs):
    """Barcode madness."""
    _ = kwargs
    day: int | str = int(inspect.currentframe().f_code.co_name.split("_")[0].strip("day"))  # type: ignore[union-attr]
    part_2 = kwargs.get("part") == "2"
    if example:
        day = """rgbrgbrgbr\n?rv\no??v???y\n??bg?v??\n??b?????\n???"""
        if part_2:
            day = """rro??\n?g\n?g???\n??r?????\n??g?\n??\nyy?v?o\n???v\nb?g??\n?y??v?or\n????r?o\n??\n?????\n?r??v?r"""
    puzzle = get_input(day=day, separator="\n", cast=None, override=override)
    answer = 0
    if part_2:
        puzzle = ["".join(puzzle)]
    for barcode in puzzle:
        log.debug(barcode)
        colors = set(barcode)
        # Special case some part 1 patterns.
        if len(colors) == 1 or (len(colors) == 2 and "?" in colors):
            log.debug("%s size 1", barcode)
            answer += 1
            continue
        colors.discard("?")
        for size in range(len(colors), len(barcode) + 1):
            barcode_array = np.array(list(barcode))
            if part_2 and size % 100 == 0:
                log.info("Testing size = %d", size)
            pad = (size - len(barcode) % size) % size
            barcode_array = np.pad(barcode_array, (0, pad), mode="constant", constant_values="?")
            barcode_array = np.reshape(barcode_array, (-1, size))
            # Check each column and make sure we only have one color and ? in it.
            for column in barcode_array.T:
                unique = np.unique(column).size
                log.debug("%s %s %d %s", size, column, unique, "?" in column)
                if unique > 2 or (unique == 2 and "?" not in column):
                    break
            else:
                answer += size
                break
    log.info("Part %d: %s", 2 if part_2 else 1, answer)


def button_dfs(buttons, value, limit, visited, p):  # Example function for DFS
    """DFS search."""
    log.debug("In  value: %6d limit: %2s     p:%s set:%s", value, limit, p, sorted(visited))
    # _ = input()
    if value not in visited:
        visited.add(value)
        if isinstance(limit, int):
            limit -= 1
            if limit < 0:
                return
        for i, button in enumerate(buttons):
            b = [*p, i]
            log.debug("Out value: %6d limit: %2s b:%d p:%s set:%s", button(value), limit, i, b, sorted(visited))
            button_dfs(buttons, button(value), limit, visited, b)


def day5(example=False, override=False, **kwargs):
    """Elvish microwave."""
    _ = kwargs
    day: int | str = int(inspect.currentframe().f_code.co_name.split("_")[0].strip("day"))  # type: ignore[union-attr]
    if example:
        day = """[9] [*9] [/2] [1->9] [oct] [bksp]"""
    puzzle = get_input(day=day, separator=" ", cast=lambda x: x.rstrip("\n").lstrip("[").rstrip("]"), override=override)
    # Parse the puzzle into lambda functions.
    buttons = []
    for button in puzzle:
        if "*" in button:
            mul = int(button.lstrip("*"))
            buttons.append(lambda x, mul=mul: x * mul)  # noqa: FURB118
        elif "/" in button:
            div = int(button.lstrip("/"))
            buttons.append(lambda x, div=div: x // div)  # noqa: FURB118
        elif "->" in button:
            a, b = button.split("->")
            buttons.append(lambda x, a=a, b=b: int(str(x).replace(a, b)))
        elif button == "oct":
            buttons.append(lambda x: int(f"{x:o}"))
        elif button == "bksp":
            buttons.append(lambda x: int(str(x)[:-1]) if str(x)[:-1] else 0)
        else:
            new_digit = button
            buttons.append(lambda x, new_digit=new_digit: int(str(x) + new_digit))
    # Solve the puzzle.
    p1_values = {0}
    p2_values = {0}
    i = 0
    while True:
        if i < 3:
            new = {button(value) for value in p1_values for button in buttons}
            p1_values.update(new)
        if i == 3:
            log.info("Part 1: %d", sum(p1_values))
        new = {button(value) for value in p2_values for button in buttons if button(value) < 10000}
        if new == p2_values:
            break
        p2_values.update(new)
        i += 1
    log.info("Part 2: %d", sum(p2_values))


def day7(example=False, override=False, **kwargs):
    """???."""
    _ = kwargs
    day: int | str = int(inspect.currentframe().f_code.co_name.split("_")[0].strip("day"))  # type: ignore[union-attr]
    if example:
        day = ("A is at 10606,13707\nB is +17,-161 from A\nC is -91,+60 from D\nE is at 10379,13888\nG is +0,-0 from H"
               "SHOVEL is between F and C\nF is at 9960,13817\nD is between E and B")
    p = get_input(day=day, separator="\n", cast=None, override=override)
    known_loc = {}
    from_rules = {}
    between_rules = defaultdict(set)
    unknown_rules = set()
    for rule in [x.split(" ") for x in p]:
        if "at" in rule:
            x, y = map(int, rule[3].split(","))
            known_loc[rule[0]] = Coordinate([x, y])
        else:
            unknown_rules.add(" ".join(rule))
            if "from" in rule:
                pair = (rule[0], rule[-1])
                from_rules[pair] = Coordinate(tuple(map(int, rule[2].split(","))))
                from_rules[tuple(reversed(pair))] = Coordinate(tuple(map(int, rule[2].split(",")))) * -1
            elif "between" in rule:
                between_rules[rule[3], rule[5]].add(rule[0])
                between_rules[rule[5], rule[3]].add(rule[0])
    # Alias nodes.
    aliases = set()
    new_aliases = {None}
    while new_aliases != aliases:
        new_aliases = aliases.copy()
        for rule in [x.split(" ") for x in unknown_rules]:
            if "between" in rule:
                outer = (rule[3], rule[5])
                # Between rules that share outer points which means the inner points are at the same location.
                for point in between_rules.get(outer, {}):
                    if point != rule[0]:
                        aliases.add(f"{point} is +0,-0 from {rule[0]}")
                # Middle and one side match that means the other side is at the same location.
                for pair, middle in between_rules.items():
                    if middle == {rule[0]}:
                        common = set(pair).intersection(set(outer))
                        if len(common) == 1:
                            a = set(pair).difference(common).pop()
                            b = set(outer).difference(common).pop()
                            aliases.add(f"{b} is +0,-0 from {a}")
                # Two between rules offset by the same distance means that the middle point is offset the same amount.
                for first_pair, first_coord in [(k, v) for k, v in from_rules.items() if k[1] == rule[3]]:
                    for second_pair, second_coord in [(k, v) for k, v in from_rules.items() if k[1] == rule[5]]:
                        if first_coord == second_coord and (first_pair[0], second_pair[0]) in between_rules:
                            other_point = between_rules[first_pair[0], second_pair[0]].pop()
                            between_rules[first_pair[0], second_pair[0]].add(other_point)
                            aliases.add(f"{other_point} is {first_coord[0] * 1},{first_coord[1] * 1} from {rule[0]}")
    unknown_rules.update(aliases)
    try:
        while "X" not in known_loc:
            to_remove = set()
            for rule in [x.split(" ") for x in unknown_rules]:
                if "from" in rule:
                    first = rule[0]
                    second = rule[-1]
                    if second in known_loc:
                        x, y = map(int, rule[2].split(","))
                        known_loc[first] = known_loc[second] + (x, y)
                    elif first in known_loc:
                        x, y = map(int, rule[2].split(","))
                        known_loc[second] = known_loc[first] - (x, y)
                if "between" in rule:
                    left = rule[3]
                    middle = rule[0]
                    right = rule[5]
                    if left in known_loc and right in known_loc:
                        known_loc[middle] = ((known_loc[left] - known_loc[right]) * 0.5) + known_loc[right]
                    elif middle in known_loc and left in known_loc:
                        known_loc[right] = (known_loc[middle] - known_loc[left]) + known_loc[middle]
                    elif middle in known_loc and right in known_loc:
                        known_loc[left] = (known_loc[middle] - known_loc[right]) + known_loc[middle]
            unknown_rules = unknown_rules.difference(to_remove)
    except KeyboardInterrupt:
        log.info("stop")
    g = nx.DiGraph()
    for rule in [x.split(" ") for x in unknown_rules]:
        if "from" in rule:
            first = rule[0]
            second = rule[-1]
            g.add_edge(first, second)
            g.add_edge(second, first)
        if "between" in rule:
            left = rule[3]
            middle = rule[0]
            right = rule[5]
            g.add_edge(left, middle)
            g.add_edge(right, middle)
    color_map = []
    for node in g:
        if node == "X":
            color_map.append("red")
        elif node == "SHOVEL":
            color_map.append("yellow")
        elif node in known_loc:
            color_map.append("green")
        else:
            color_map.append("blue")
    if kwargs.get("draw"):
        pos = nx.spring_layout(g, k=2, scale=5.0, seed=42)
        nx.draw(g, pos, with_labels=True, node_color=color_map)
        plt.show()
    log.info("Shovel: %d,%d", *known_loc["SHOVEL"])
    log.info("X: %d,%d", *known_loc.get("X", (0, 0)))


def day8(example=False, override=False, **kwargs):
    """???."""
    _ = kwargs
    day: int | str = int(inspect.currentframe().f_code.co_name.split("_")[0].strip("day"))  # type: ignore[union-attr]
    if example:
        day = """Seed: abcde\nPassword start: 60\nPassword length: 8"""
    p: any = get_input(day=day, separator="\n", cast=None, override=override)  # pyright: ignore[reportGeneralTypeIssues]
    log.info(p)
    p1 = p2 = 0
    seed = p[0].split(" ")[1]
    start = int(p[1].split(" ")[2])
    start += 100000000000000
    length = int(p[2].split(" ")[2])
    password = " " + seed
    i = 1
    while len(password) < start + length:
        password += "".join(reversed(password[i:i + i]))
        log.debug("%s %s", i, password)
        # _ = input()
        i += 1
    log.info(password[start:start + length])
    # for x in p:
    #     p1 += x
    log.info("Part 1: %s", p1)
    log.info("Part 2: %s", p2)


def hamiltonian(graph):
    """
    Googling states that the loop is called a Hamiltonian cycle.

    Returns:
        list | None
    """
    start = next(iter(graph))
    path = [start]
    visited = {start}
    stack = [iter(graph.neighbors(start))]

    while stack:
        if len(path) == len(graph):
            return path
        try:
            neighbor = next(stack[-1])
        except StopIteration:
            stack.pop()
            visited.remove(path.pop())
            continue

        if neighbor not in visited:
            visited.add(neighbor)
            path.append(neighbor)
            stack.append(iter(graph.neighbors(neighbor)))
    return None


def day9(example=False, override=False, **kwargs):
    """???."""
    from numpy.lib.stride_tricks import sliding_window_view
    _ = kwargs
    day: int | str = int(inspect.currentframe().f_code.co_name.split("_")[0].strip("day"))  # type: ignore[union-attr]
    if example:
        day = ("...#..\n"
               "......\n"
               "F...F.\n"
               "L..7..\n"
               "......\n"
               "...#..")
        if kwargs.get("other"):
            day = ("..........\n"
                   ".|.F..|...\n"
                   "..|....-..\n"
                   "...L.F-..J\n"
                   "L...#...-.\n"
                   ".....-...|\n"
                   "..7#L..|..\n"
                   "|.........\n"
                   "..||..-.-.\n"
                   "..........")
    wire_decoder = {frozenset([(1, 0), (0, 1)]): "F",
                    frozenset([(-1, 0), (0, 1)]): "L",
                    frozenset([(1, 0), (0, -1)]): "7",
                    frozenset([(-1, 0), (0, -1)]): "J",
                    frozenset([(0, -1), (0, 1)]): "-",
                    frozenset([(-1, 0), (1, 0)]): "|"}
    print_time = {"|": 2, "-": 3, "F": 5, "7": 7, "L": 11, "J": 13}
    mainboard = get_np_input(day=day, separator="\n", cast=None, splitter=list, dtype=str, override=override)
    mainboard = np.pad(mainboard, 1, mode="constant", constant_values="#")
    # print_np(mainboard)
    graph = nx.Graph()
    offset = Coordinate((-1, -1))
    for row in range(mainboard.shape[0] - 1):
        for col in range(mainboard.shape[1] - 1):
            # print_np(mainboard[row:row + 2, col:col + 2])
            if mainboard[row, col] == "#":
                continue
            this = Coordinate(row, col)
            if mainboard[row, col] in {".", "|", "7", "F"} and mainboard[row + 1, col] in {".", "|", "J", "L"}:
                # log.info("Adding edge between (%d,%d) and (%d,%d)", row, col, row + 1, col)
                below = Coordinate(row + 1, col)
                graph.add_node(this + offset, shape=mainboard[*this])
                graph.add_node(below + offset, shape=mainboard[*below])
                graph.add_edge(this + offset, below + offset)
            if mainboard[row, col] in {".", "-", "L", "F"} and mainboard[row, col + 1] in {".", "-", "J", "7"}:
                # log.info("Adding edge between (%d,%d) and (%d,%d)", row, col, row, col + 1)
                right = Coordinate(row, col + 1)
                graph.add_node(this + offset, shape=mainboard[*this])
                graph.add_node(right + offset, shape=mainboard[*right])
                graph.add_edge(this + offset, right + offset)
    changed = True
    while changed:
        changed = False
        for node, data in graph.nodes(data=True):
            # if node == Coordinate(5, 1):
            #     breakpoint()
            if data["shape"] != ".":
                continue
            neighbors = set(graph.neighbors(node))
            must_connect = set()
            possible_connect = set()
            for neighbor in neighbors:
                if graph.nodes[neighbor]["shape"] == ".":
                    possible_connect.add(neighbor)
                v = neighbor - node
                if (v == Coordinate(-1, 0) and graph.nodes[neighbor]["shape"] in {"|", "F", "7"}) or\
                   (v == Coordinate(1, 0) and graph.nodes[neighbor]["shape"] in {"|", "L", "J"}) or \
                   (v == Coordinate(0, -1) and graph.nodes[neighbor]["shape"] in {"-", "F", "L"}) or \
                   (v == Coordinate(0, 1) and graph.nodes[neighbor]["shape"] in {"-", "7", "J"}):
                    must_connect.add(neighbor)
            d = None
            if len(must_connect) == 2:
                d = frozenset(neighbor - node for neighbor in must_connect)
                for neighbor in possible_connect:
                    graph.remove_edge(node, neighbor)
            elif len(must_connect.union(possible_connect)) == 2:
                d = frozenset(neighbor - node for neighbor in must_connect.union(possible_connect))
            if d:
                data["shape"] = wire_decoder.get(d, "?")
                changed = True

    ans = 0
    for node, data in graph.nodes(data=True):
        if data["shape"] not in {".", "#"}:
            ans += print_time[data["shape"]] * (1 + node[0] + node[1] * 1000)
            # log.info("%d * (1 + %d + %d)", print_time[data["shape"]], node[0], node[1] * 1000)
    log.info("Part 1: %d", ans)
    cycle = hamiltonian(graph)
    # log.info(cycle)
    cycle.append(cycle[0])
    for i in range(len(cycle) - 2):
        s, m, e = cycle[i:i + 3]
        if graph.nodes[m]["shape"] == ".":
            d = frozenset([s - m, e - m])
            graph.nodes[m]["shape"] = wire_decoder.get(d, "?")

    ans = 0
    for node, data in graph.nodes(data=True):
        if data["shape"] not in {".", "#"}:
            ans += print_time[data["shape"]] * (1 + node[0] + node[1] * 1000)
    log.info("Part 2: %d", ans)

    if kwargs.get("draw"):
        color_map = ["green" if node in cycle else "lightblue" for node in graph.nodes]
        # pos = nx.spring_layout(graph, k=2, scale=5.0, seed=42)
        pos = {(row, col): (col, -row) for row, col in graph.nodes}
        labels = nx.get_node_attributes(graph, "shape")
        nx.draw(graph, pos, labels=labels, with_labels=True, node_color=color_map)
        plt.axis("equal")
        plt.show()


def day11(example=False, override=False, **kwargs):
    """???."""
    _ = kwargs
    day: int | str = int(inspect.currentframe().f_code.co_name.split("_")[0].strip("day"))  # type: ignore[union-attr]
    if example:
        day = """acc = acc + 48 if acc < 460
acc = 1538 - acc
acc = 2109 - acc if acc > 1055
acc = acc + 513
acc = acc + -8 if acc > 1554
acc = 3937 - acc
acc = 4773 - acc if acc > 2385
acc = acc + 1 if acc > 2380
acc = 4765 - acc if acc < 2382
acc = acc + -1 if acc < 2384
acc = 4769 - acc if acc < 2385
acc = acc + -359"""
    p = get_input(day=day, separator="\n", cast=None, override=override)
    # p = get_np_input(day=day, separator="\n", cast=None, splitter=list, dtype=str, override=override)
    log.info(p)
    acc = 2026
    for x in p:
        log.info("before: %s", x)
        x = x.split("=")[1].strip()
        x = x + " else acc" if "if" in x else x
        acc = eval(x)
    log.info("Part 1: %s", acc)


# Template
def dayx(example=False, override=False, **kwargs):
    """???."""
    _ = kwargs
    day: int | str = int(inspect.currentframe().f_code.co_name.split("_")[0].strip("day"))  # type: ignore[union-attr]
    if example:
        day = """"""
    p = get_input(day=day, separator="\n", cast=None, override=override)
    # p = get_np_input(day=day, separator="\n", cast=None, splitter=list, dtype=str, override=override)
    log.info(p)
    p1 = p2 = 0
    # for x in p:
    #     p1 += x
    log.info("Part 1: %s", p1)
    log.info("Part 2: %s", p2)



def main(argv=None):
    """Command line interface."""
    argparser = ArgumentParser(prog=_NAME)
    argparser.add_argument("--day", type=int, default=1, help="AoC day to run.")
    argparser.add_argument("--example", dest="example", action="store_true", default=False,
                           help="Run the code against the puzzle example.")
    argparser.add_argument("--override", dest="override", action="store_true", default=False,
                           help="Override the stored puzzle input data.")
    argparser.add_argument("--debug", dest="debug", action="store_true", default=False,
                           help="Set debug logging level.")
    args, unknown = argparser.parse_known_args(argv)
    kwargs = {x.removeprefix("--").split("=")[0]: x.split("=")[1] for x in unknown}
    if args.debug:
        log.setLevel(logging.DEBUG)
    if hasattr(sys.modules[__name__], f"day{args.day}"):
        day = getattr(sys.modules[__name__], f"day{args.day}")
        day(**vars(args), **kwargs)
    else:
        log.info("%s.py does not have a function called day%s", _NAME, args.day)


if __name__ == "__main__":
    sys.exit(main())
