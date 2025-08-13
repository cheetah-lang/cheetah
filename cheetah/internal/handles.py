from typing import Generic, TypeVar, Type
from weakref import WeakKeyDictionary, WeakValueDictionary
from dataclasses import dataclass

T = TypeVar("T")


@dataclass(frozen=True, order=True)
class Handle:
    # short monotonically-increasing id for debug purposes
    id: int

    def __eq__(self, other):
        return id(self) == id(other)


class IdMap(Generic[T]):
    handle_to_val: WeakKeyDictionary[Handle, T]

    next_id: int

    def __init__(self, handle_type: Type[Handle]):
        self.handle_to_val = WeakKeyDictionary()
        self.next_id = 0
        self.handle_type = handle_type

    def insert(self, val: T) -> Handle:
        handle = self.handle_type(self.next_id)
        self.handle_to_val[handle] = val
        self.next_id += 1
        return handle

    def __getitem__(self, handle: Handle) -> T:
        return self.handle_to_val[handle]

    def __contains__(self, handle: Handle) -> bool:
        return handle in self.handle_to_val


class UniqueCache(Generic[T]):
    # Use weak references to allow garbage collection
    val_to_handle: WeakValueDictionary[T, Handle]
    handle_to_val: WeakKeyDictionary[Handle, T]

    next_id: int

    def __init__(self, handle_type: Type[Handle]):
        self.val_to_handle = WeakValueDictionary()
        self.handle_to_val = WeakKeyDictionary()
        self.next_id = 0
        self.handle_type = handle_type

    def get_id(self, val: T) -> Handle:
        if val not in self.val_to_handle:
            handle = self.handle_type(self.next_id)
            self.val_to_handle[val] = handle
            self.handle_to_val[handle] = val
            self.next_id += 1
        return self.val_to_handle[val]

    def __getitem__(self, handle: Handle) -> T:
        return self.handle_to_val[handle]

    def __contains__(self, handle: Handle) -> bool:
        return handle in self.handle_to_val
