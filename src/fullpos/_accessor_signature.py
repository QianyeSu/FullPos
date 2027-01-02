"""Lazy signature derivation and forwarding descriptors for public API wrappers."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any


def derive_signature(
    base_sig: inspect.Signature,
    *,
    replace_first_pos: str | None = None,
    pos_params: Sequence[inspect.Parameter] | None = None,
    drop: Sequence[str] = (),
    promote_kw_to_pos: Sequence[str] = (),
    insert_kw_before: Mapping[str, Sequence[inspect.Parameter]] | None = None,
    default_overrides: Mapping[str, Any] | None = None,
    return_annotation: Any = inspect.Signature.empty,
    keep_var_kw: bool = True,
) -> inspect.Signature:
    """Derive a derived ``inspect.Signature`` from ``base_sig`` without duplicating parameters."""
    drop_set = frozenset(drop)
    promote_set = frozenset(promote_kw_to_pos)
    overrides = default_overrides or {}
    inserts = insert_kw_before or {}

    raw_params = list(base_sig.parameters.values())
    pos_out: list[inspect.Parameter] = []
    kw_out: list[inspect.Parameter] = []
    var_kw: inspect.Parameter | None = None

    promoted_by_name: dict[str, inspect.Parameter] = {}
    for p in raw_params:
        if p.kind is inspect.Parameter.KEYWORD_ONLY and p.name in promote_set:
            promoted_by_name[p.name] = p.replace(
                kind=inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=overrides.get(p.name, p.default),
            )

    if pos_params is not None:
        pos_out.extend(pos_params)
        leading_skip = True
    else:
        leading_skip = False

    replaced_first = False
    for p in raw_params:
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            if keep_var_kw:
                var_kw = p
            continue
        if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            if leading_skip:
                continue
            if replace_first_pos is not None and not replaced_first:
                pos_out.append(
                    inspect.Parameter(
                        replace_first_pos,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                )
                replaced_first = True
                continue
            if p.name in drop_set:
                continue
            pos_out.append(
                p.replace(default=overrides[p.name]) if p.name in overrides else p
            )
            continue
        # KEYWORD_ONLY
        if p.name in promote_set or p.name in drop_set:
            continue
        if p.name in inserts:
            kw_out.extend(inserts[p.name])
        kw_out.append(
            p.replace(default=overrides[p.name]) if p.name in overrides else p
        )

    for name in promote_kw_to_pos:
        if name not in promoted_by_name:
            raise KeyError(f"promote_kw_to_pos parameter {name!r} not in signature")
        pos_out.append(promoted_by_name[name])

    # Handle trailing inserts for parameter names not present (none expected normally)
    params = [*pos_out, *kw_out]
    if var_kw is not None:
        params.append(var_kw)
    ret = (
        base_sig.return_annotation
        if return_annotation is inspect.Signature.empty
        else return_annotation
    )
    return inspect.Signature(parameters=params, return_annotation=ret)


def bind_signature_kwargs(
    sig: inspect.Signature,
    *args: Any,
    var_kw_name: str | None = None,
    **kwargs: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bind ``(*args, **kwargs)`` to ``sig``, apply defaults, and split ``**var_kw``."""
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    named = dict(bound.arguments)
    extra: dict[str, Any] = {}
    if var_kw_name is not None and var_kw_name in named:
        extra = dict(named.pop(var_kw_name))
    return named, extra


# Bound accessor callable exposing a lazily derived ``__signature__``.
class _BoundForwardedMethod:
    __slots__ = ("__doc__", "__name__", "__qualname__", "_desc", "_instance")

    def __init__(self, desc: ForwardedAccessorMethod, instance: Any) -> None:
        self._desc = desc
        self._instance = instance
        self.__name__ = desc.__name__
        self.__qualname__ = desc.__qualname__
        self.__doc__ = desc.__doc__

    @property
    def __signature__(self) -> inspect.Signature:
        return self._desc._get_bound_signature()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._desc._invoke(self._instance, args, kwargs)


# Descriptor deriving an accessor method signature lazily from a canonical target.
class ForwardedAccessorMethod:
    __slots__ = (
        "__doc__",
        "__name__",
        "__qualname__",
        "_add_kw_before",
        "_bound_sig",
        "_default_overrides",
        "_dispatch",
        "_drop",
        "_promote_kw_to_pos",
        "_return_annotation",
        "_target_resolver",
        "_unbound_sig",
        "_var_kw_name",
    )

    def __init__(
        self,
        target_resolver: Callable[[], Callable[..., Any]],
        dispatch: Callable[[Any, dict[str, Any], dict[str, Any]], Any],
        *,
        doc: str,
        drop: Sequence[str] = (),
        promote_kw_to_pos: Sequence[str] = (),
        insert_kw_before: Mapping[str, Sequence[inspect.Parameter]] | None = None,
        default_overrides: Mapping[str, Any] | None = None,
        return_annotation: Any = inspect.Signature.empty,
        var_kw_name: str | None = None,
    ) -> None:
        self._target_resolver = target_resolver
        self._dispatch = dispatch
        self.__doc__ = doc
        self.__name__ = ""
        self.__qualname__ = ""
        self._drop = tuple(drop)
        self._promote_kw_to_pos = tuple(promote_kw_to_pos)
        self._add_kw_before = dict(insert_kw_before) if insert_kw_before else None
        self._default_overrides = dict(default_overrides) if default_overrides else None
        self._return_annotation = return_annotation
        self._var_kw_name = var_kw_name
        self._unbound_sig: inspect.Signature | None = None
        self._bound_sig: inspect.Signature | None = None

    def __set_name__(self, owner: type[Any], name: str) -> None:
        self.__name__ = name
        self.__qualname__ = f"{owner.__qualname__}.{name}"

    def _ensure_signatures(self) -> tuple[inspect.Signature, inspect.Signature]:
        if self._unbound_sig is None or self._bound_sig is None:
            base_sig = inspect.signature(self._target_resolver())
            unbound = derive_signature(
                base_sig,
                replace_first_pos="self",
                drop=self._drop,
                promote_kw_to_pos=self._promote_kw_to_pos,
                insert_kw_before=self._add_kw_before,
                default_overrides=self._default_overrides,
                return_annotation=self._return_annotation,
            )
            bound = inspect.Signature(
                parameters=list(unbound.parameters.values())[1:],
                return_annotation=unbound.return_annotation,
            )
            self._unbound_sig = unbound
            self._bound_sig = bound
        return self._unbound_sig, self._bound_sig

    def _get_bound_signature(self) -> inspect.Signature:
        return self._ensure_signatures()[1]

    @property
    def __signature__(self) -> inspect.Signature:
        return self._ensure_signatures()[0]

    def _invoke(
        self, instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        _, bound_sig = self._ensure_signatures()
        named, extra = bind_signature_kwargs(
            bound_sig, *args, var_kw_name=self._var_kw_name, **kwargs
        )
        return self._dispatch(instance, named, extra)

    def __call__(self, instance: Any, *args: Any, **kwargs: Any) -> Any:
        return self._invoke(instance, args, kwargs)

    def __get__(self, instance: Any, owner: type[Any] | None = None) -> Any:
        if instance is None:
            return self
        return _BoundForwardedMethod(self, instance)
