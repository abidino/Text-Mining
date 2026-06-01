from enum import Enum


class EntityType(str, Enum):
    ANNOTATION = "ANNOTATION"
    CONFIG_KEY = "CONFIG_KEY"
    CLASS_NAME = "CLASS_NAME"
    EXCEPTION = "EXCEPTION"
    DEPENDENCY = "DEPENDENCY"
