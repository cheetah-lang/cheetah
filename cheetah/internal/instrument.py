import ast
import inspect
import textwrap
from types import FunctionType, CodeType, CellType


def instrument_function(
    func,
    assign_fn,
    assign_fn_name="_register_9906ce9c_613b_4a70_8c60_609b359c285f",
    wrapper_fn_name="_wrapper_3e549302_6aea_4c41_8e2e_4b2c54512028",
):
    # if 'func' already closes over 'assign_fn', it's already instrumented; return it as is.
    # We check this by checking 'co_freevars' of the function object.
    if assign_fn_name in func.__code__.co_freevars:
        return func

    # Get the source code of the function
    lines, lnum = inspect.getsourcelines(func)
    source = textwrap.dedent("".join(lines))

    # Parse the source into an AST
    tree = ast.parse(source)

    class Instrumentor(ast.NodeTransformer):
        def _create_register_call(self, target):
            return ast.Expr(
                ast.Call(
                    func=ast.Name(id=assign_fn_name, ctx=ast.Load()),
                    args=[
                        ast.Constant(value=target),
                        ast.Name(id=target, ctx=ast.Load()),
                    ],
                    keywords=[],
                )
            )

        def _handle_targets(self, targets, register_calls=None):
            if register_calls is None:
                register_calls = []
            for target in targets:
                if isinstance(target, ast.Name):
                    register_calls.append(self._create_register_call(target.id))
                elif isinstance(target, (ast.Tuple, ast.List)):
                    self._handle_targets(target.elts, register_calls)
            return register_calls

        def visit_Assign(self, node):
            self.generic_visit(node)
            register_calls = self._handle_targets(node.targets)
            return [node] + register_calls

        def visit_For(self, node):
            self.generic_visit(node)
            register_calls = self._handle_targets([node.target])
            node.body = register_calls + node.body
            return node

        def visit_With(self, node):
            self.generic_visit(node)
            register_calls = []
            for item in node.items:
                if item.optional_vars:
                    register_calls.extend(self._handle_targets([item.optional_vars]))
            node.body = register_calls + node.body
            return node

        def visit_FunctionDef(self, node):
            self.generic_visit(node)
            register_calls = []
            for arg in node.args.args:
                register_calls.append(self._create_register_call(arg.arg))
            node.body = register_calls + node.body
            return node

    new_tree = Instrumentor().visit(tree)

    # Get free variables directly from the function object
    free_vars = func.__code__.co_freevars

    # Create a wrapper function that takes closure variables and _register as arguments
    wrapper_func = ast.FunctionDef(
        name=wrapper_fn_name,
        args=ast.arguments(
            args=[ast.arg(arg=assign_fn_name)]
            + [ast.arg(arg=var) for var in free_vars],
            posonlyargs=[],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[
            ast.FunctionDef(
                name=new_tree.body[0].name,
                args=new_tree.body[0].args,
                body=new_tree.body[0].body,
                decorator_list=[],
            ),
            ast.Return(value=ast.Name(id=new_tree.body[0].name, ctx=ast.Load())),
        ],
        decorator_list=[],
    )

    new_tree.body = [wrapper_func]

    # Fix line numbers
    ast.fix_missing_locations(new_tree)
    ast.increment_lineno(new_tree, lnum - 1)

    # Compile the modified AST
    compiled = compile(new_tree, func.__code__.co_filename, "exec")

    # Execute the compiled code in a new namespace
    temp_namespace = {}
    exec(compiled, temp_namespace)

    # Get the wrapper function
    wrapper = temp_namespace[wrapper_fn_name]

    # Get closure values
    closure_values = [cell.cell_contents for cell in func.__closure__ or []]

    # Call the wrapper with _register and closure values to get the instrumented inner function
    instrumented = wrapper(assign_fn, *closure_values)

    # Create a new function object with the original function's globals
    instrumented_with_globals = FunctionType(
        instrumented.__code__,
        func.__globals__,
        instrumented.__name__,
        instrumented.__defaults__,
        instrumented.__closure__,
    )

    # Copy other relevant attributes
    for attr in ["__doc__", "__annotations__", "__kwdefaults__", "__module__"]:
        if hasattr(instrumented, attr):
            setattr(instrumented_with_globals, attr, getattr(instrumented, attr))

    return instrumented_with_globals
