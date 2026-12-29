def isValid(o):
    return not getattr(o, "_deleted", False)
def delete(o):
    o._delete()
